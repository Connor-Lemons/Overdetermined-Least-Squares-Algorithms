"""
randls.py -- Randomized solvers for overdetermined least squares, min ||b - A x||_2, m >> n.

Implements the four methods in randomized_ls_algorithms.tex (algorithm numbers refer to it):

    sas                 Sketch-and-solve                              (Alg. 2)
    iterative_sketch    Iterative sketching with damping / momentum   (Alg. 3)
    spir                Sketch-and-precondition w/ iterative refinement (Algs. 4-5)
    cqrrpt / cqrrpt_lstsq  CholeskyQR w/ randomization and pivoting  (Algs. 6-7)

plus the shared pieces (sparse sign sketch, sketch-and-factor front end), classical
baselines (Householder QR via LAPACK dgels, SVD via gelsd, pivoted QR via gelsy),
and error metrics (forward error, residual suboptimality, Karlson-Walden backward
error estimate).

Conventions
-----------
* A may be a dense numpy array (m x n) or a scipy.sparse matrix; b is a 1-D array.
* Every solver returns (x, info) where info is a dict with iteration counts and a
  timing breakdown (seconds), so experiments can report where time goes.
* Never form A R^{-1} or R^{-1}: every R^{-1} / R^{-T} is a triangular solve.
* Randomness: pass `rng` (np.random.Generator) or `seed` for reproducibility.

References: Epperly-Meier-Nakatsukasa arXiv:2406.03468 (SPIR); Epperly SIMAX 45(4) 2024
(iterative sketching); Melnichenko et al. arXiv:2311.08316 (CQRRPT); see the .tex file.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.linalg import blas as _blas
from scipy.linalg import lapack as _lapack

EPS = np.finfo(np.float64).eps          # 2.2e-16  (machine epsilon)
U_ROUND = EPS / 2                       # 1.1e-16  (unit roundoff u)

__all__ = [
    "sparse_sign", "sketch_and_factor", "sas", "iterative_sketch", "spir",
    "cqrrpt", "cqrrpt_lstsq", "qr_lstsq", "svd_lstsq", "qrcp_lstsq",
    "forward_error", "residual_suboptimality", "backward_error_kw",
]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _rng(rng=None, seed=None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def _trsv_upper(R, v, trans=False):
    """Solve R y = v (trans=False) or R^T y = v (trans=True), R upper triangular."""
    return sla.solve_triangular(R, v, lower=False, trans="T" if trans else "N",
                                check_finite=False)


def _matvec(A, x):
    return A @ x


def _rmatvec(A, r):
    return A.T @ r


# ----------------------------------------------------------------------------
# Sparse sign embedding (Alg. 1)
# ----------------------------------------------------------------------------
def sparse_sign(d: int, m: int, zeta: int = 8, rng=None, seed=None) -> sp.csc_matrix:
    """
    d x m sparse sign embedding: each column has exactly `zeta` nonzeros in distinct,
    uniformly random rows, with values +-1/sqrt(zeta).  E[S^T S] = I.

    Construction is fully vectorized: sample zeta row indices per column, then
    resample only the (rare, prob ~ zeta^2/(2d)) columns that drew a duplicate.
    """
    rng = _rng(rng, seed)
    zeta = int(min(zeta, d))
    rows = rng.integers(0, d, size=(m, zeta), dtype=np.int64)
    if zeta > 1:
        while True:
            rows.sort(axis=1)
            dup = np.any(rows[:, 1:] == rows[:, :-1], axis=1)
            nd = int(dup.sum())
            if nd == 0:
                break
            rows[dup] = rng.integers(0, d, size=(nd, zeta), dtype=np.int64)
    signs = rng.integers(0, 2, size=m * zeta).astype(np.float64)
    data = (2.0 * signs - 1.0) / np.sqrt(zeta)
    indptr = np.arange(0, m * zeta + 1, zeta, dtype=np.int64)
    return sp.csc_matrix((data, rows.ravel(), indptr), shape=(d, m))


#: Threads used to apply the sparse sketch (scipy's sparse kernels release the GIL).
#: None -> os.cpu_count().  Set to 1 for single-threaded timing runs, together with
#: the BLAS thread count (e.g. threadpoolctl.threadpool_limits(1)).
SKETCH_THREADS = None


def _apply_sketch(S, A):
    """
    S @ A as a dense d x n array, for dense or sparse A.

    Dense A is processed in row blocks:  S A = sum_k S[:, rows_k] A[rows_k, :].
    Why (implementation, not mathematics): scipy's CSC-times-dense kernel runs on one thread
    and needs a row-major operand (it silently copies a column-major A first).  Row blocks
    are independent, so they run in parallel (scipy releases the GIL); one block per worker.
    For column-major A each block is copied to row-major (one extra pass over A in total).
    Result is identical to S @ A up to the order of floating-point additions.
    """
    if sp.issparse(A):
        return (S @ A).toarray()
    import os
    from concurrent.futures import ThreadPoolExecutor
    m, n = A.shape
    S = S.tocsc()
    workers = SKETCH_THREADS or os.cpu_count() or 1
    # One contiguous block of rows per worker.  (Smaller blocks would bound the row-major
    # copy buffer, but every block adds a d x n partial result, a cost that grows with d
    # and would bias sketch-size comparisons.)
    B = -(-m // workers)
    starts = list(range(0, m, B))
    ind, dat, ptr = S.indices, S.data, S.indptr

    def block(a):
        b = min(a + B, m)
        p0, p1 = ptr[a], ptr[b]
        Sb = sp.csc_matrix((dat[p0:p1], ind[p0:p1], ptr[a:b + 1] - p0), shape=(S.shape[0], b - a))
        return Sb @ np.ascontiguousarray(A[a:b])

    if workers == 1 or len(starts) == 1:
        out = np.zeros((S.shape[0], n))
        for a in starts:
            out += block(a)
        return out
    groups = [starts[i::workers] for i in range(workers)]

    def run(group):
        acc = np.zeros((S.shape[0], n))
        for a in group:
            acc += block(a)
        return acc

    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(run, groups))


# ----------------------------------------------------------------------------
# Shared front end: sketch once, factor once (Alg. 2 lines 1-4)
# ----------------------------------------------------------------------------
def sketch_and_factor(A, b, d: int, zeta: int, rng=None, seed=None):
    """
    Draw S (d x m), form [SA, Sb], and compute R and x0 = argmin ||S(b - A x)||.

    Trick: one QR of the augmented sketch [SA  Sb] (mode='r', Q never formed):
        [SA Sb] = Q [[R, z], [0, rho]]   =>   z = Q_1^T (Sb),   x0 = R^{-1} z,
    and rho = ||S(b - A x0)|| is the sketched residual of the sketch-and-solve solution.

    Returns dict with keys R, x0, rho, S, timings.
    """
    rng = _rng(rng, seed)
    m, n = A.shape
    if d <= n:
        raise ValueError(f"sketch size d={d} must exceed n={n}")
    t0 = time.perf_counter()
    S = sparse_sign(d, m, zeta, rng=rng)
    t1 = time.perf_counter()
    Y = np.empty((d, n + 1), order="F")
    Y[:, :n] = _apply_sketch(S, A)
    Y[:, n] = S @ b
    t2 = time.perf_counter()
    Raug = sla.qr(Y, mode="r", overwrite_a=True, check_finite=False)[0]
    R = np.triu(Raug[:n, :n])
    z = Raug[:n, n].copy()
    rho = abs(Raug[n, n]) if Raug.shape[0] > n else 0.0
    diag = np.abs(np.diag(R))
    if diag.min() <= EPS * diag.max() * n:
        warnings.warn("Sketch is numerically rank deficient: R is (near) singular. "
                      "SAS/SPIR/iterative sketching assume full column rank; use cqrrpt_lstsq.",
                      RuntimeWarning, stacklevel=2)
    x0 = _trsv_upper(R, z)
    t3 = time.perf_counter()
    return dict(R=R, x0=x0, rho=rho, S=S, d=d, zeta=zeta,
                timings=dict(build_S=t1 - t0, apply_S=t2 - t1, factor=t3 - t2))


def _d_from_gamma(gamma, n):
    return int(np.ceil(gamma * n))


# ----------------------------------------------------------------------------
# 1. Sketch-and-solve (Alg. 2)
# ----------------------------------------------------------------------------
def sas(A, b, gamma: float = 4.0, zeta: int = 4, rng=None, seed=None):
    """
    Sketch-and-solve.  x = argmin ||S(b - A x)||.

    Accuracy (Gaussian-like S, eta ~ sqrt(n/d)): residual within a factor 1 + O(eta^2)
    of optimal; forward error O(eta * kappa * ||r*|| / (||A|| ||x*||)) -- can be large.

    info: d, cond_est (= cond(R) ~ cond(A) within (1+eta)/(1-eta)), timings.
    """
    m, n = A.shape
    d = _d_from_gamma(gamma, n)
    out = sketch_and_factor(A, b, d, zeta, rng=rng, seed=seed)
    info = dict(method="SAS", d=d, zeta=zeta, iters=0,
                cond_est=np.linalg.cond(out["R"]), timings=out["timings"])
    info["timings"]["total"] = sum(info["timings"].values())
    return out["x0"], info


# ----------------------------------------------------------------------------
# 2. Iterative sketching with damping / momentum (Alg. 3)
# ----------------------------------------------------------------------------
def iterative_sketch(A, b, gamma: float = 20.0, zeta: int = 8, variant: str = "momentum",
                     eta: float | None = None, iters: int | None = None,
                     tol: float | None = None, rng=None, seed=None, return_history=False,
                     x_true=None, front=None):
    """
    Iterative sketching (Epperly 2024 form):
        x_{i+1} = x_i + alpha * (R^T R)^{-1} A^T (b - A x_i) + beta * (x_i - x_{i-1}),
    started from the sketch-and-solve solution x_0 (x_{-1} = x_0).

    variant: 'momentum' alpha = (1-eta^2)^2,             beta = eta^2   (heavy ball, optimal)
             'damping'  alpha = (1-eta^2)^2/(1+eta^2),  beta = 0
             'basic'    alpha = 1,                       beta = 0
    eta:     distortion estimate; default sqrt(n/d) (inflate e.g. 1.1x for small d).
    iters:   number of iterations.  Default: ceil(log(u)/log(rate)) + 5, where the
             asymptotic contraction per step is eta (momentum) -- fixed count as in the
             paper, because the forward error plateaus at ~kappa*u, so an update-size
             test with tol ~ u may never fire on ill-conditioned problems.
    tol:     optional early stop when ||x_{i+1} - x_i|| <= tol * ||x_{i+1}||.
    No inner products are needed in the iteration itself.
    front:   optional output of sketch_and_factor to reuse (its d and zeta override gamma, zeta).
    """
    m, n = A.shape
    if front is not None:
        out, d, zeta = dict(front, timings={}), front["d"], front["zeta"]
    else:
        d = _d_from_gamma(gamma, n)
        out = sketch_and_factor(A, b, d, zeta, rng=rng, seed=seed)
    R, x = out["R"], out["x0"]
    if eta is None:
        eta = np.sqrt(n / d)
    e2 = eta * eta
    if variant == "momentum":
        alpha, beta, rate = (1 - e2) ** 2, e2, eta
    elif variant == "damping":
        alpha, beta, rate = (1 - e2) ** 2 / (1 + e2), 0.0, (2 * eta) / (1 + e2)
    elif variant == "basic":
        alpha, beta, rate = 1.0, 0.0, (2 - eta) * eta / (1 - eta) ** 2
    else:
        raise ValueError(variant)
    if iters is None:
        iters = int(np.ceil(np.log(U_ROUND) / np.log(min(rate, 0.99)))) + 5

    t0 = time.perf_counter()
    x_prev = x.copy()
    hist = []
    k = 0
    for k in range(1, iters + 1):
        r = b - _matvec(A, x)                       # true residual, recomputed (2mn)
        g = _rmatvec(A, r)                          # A^T r                    (2mn)
        delta = _trsv_upper(R, _trsv_upper(R, g, trans=True))   # (R^T R)^{-1} g
        x_new = x + alpha * delta
        if beta:
            x_new += beta * (x - x_prev)
        if return_history and x_true is not None:
            hist.append(np.linalg.norm(x_new - x_true) / np.linalg.norm(x_true))
        stop = tol is not None and np.linalg.norm(x_new - x) <= tol * np.linalg.norm(x_new)
        x_prev, x = x, x_new
        if stop:
            break
    t1 = time.perf_counter()
    timings = dict(out["timings"], iterate=t1 - t0)
    timings["total"] = sum(timings.values())
    info = dict(method=f"IS-{variant}", d=d, zeta=zeta, iters=k, alpha=alpha, beta=beta,
                eta=eta, timings=timings)
    if return_history:
        info["history"] = hist
    return x, info


# ----------------------------------------------------------------------------
# 3. SPIR (Algs. 4-5)
# ----------------------------------------------------------------------------
def _cg_preconditioned_normal(A, R, c, rtol, atol, maxit, hist=None):
    """
    CG on (R^{-T} A^T A R^{-1}) y = c, from y = 0  (Alg. 5).
    Operator application: solve, matvec, matvec, solve  (~4mn + 2n^2 flops).
    Stops when ||residual|| <= max(rtol*||c||, atol) or after maxit iterations.
    """
    y = np.zeros_like(c)
    w = c.copy()
    p = w.copy()
    rho = w @ w
    thresh = max(rtol * np.sqrt(rho), atol)
    if np.sqrt(rho) <= thresh:
        return y, 0
    k = 0
    for k in range(1, maxit + 1):
        z = _trsv_upper(R, _rmatvec(A, _matvec(A, _trsv_upper(R, p))), trans=True)
        a = rho / (p @ z)
        y += a * p
        w -= a * z
        rho_new = w @ w
        if hist is not None:
            hist.append(np.sqrt(rho_new / (c @ c)))
        if np.sqrt(rho_new) <= thresh:
            break
        p = w + (rho_new / rho) * p
        rho = rho_new
    return y, k


def spir(A, b, gamma: float = 12.0, zeta: int = 8, refinement_steps: int = 2,
         rtol: float = EPS, maxit: int = 100, rng=None, seed=None, return_history=False,
         front=None):
    """
    Sketch-and-precondition with iterative refinement (Epperly-Meier-Nakatsukasa).

        x_0 = sketch-and-solve solution
        for i = 0, 1:
            r_i  = b - A x_i                       (true residual)
            c_i  = R^{-T} A^T r_i
            solve (R^{-T} A^T A R^{-1}) dy = c_i   by CG from 0
            x_{i+1} = x_i + R^{-1} dy

    x_1 is forward stable, x_2 backward stable (paper, under kappa*u << 1).

    Inner stopping (our simplification of the paper's rule): stop CG when the CG residual
    is below max(rtol*||c_i||, eps*||R x_i||).  The absolute floor eps*||R x_i|| ~ eps*||A x_i||
    is the rounding level of the full problem; it stops step 2 (whose RHS is already
    rounding-sized) once nothing more can be gained.  maxit caps each inner solve.
    front: optional output of sketch_and_factor to reuse (its d and zeta override gamma, zeta).
    """
    m, n = A.shape
    if front is not None:
        out, d, zeta = dict(front, timings={}), front["d"], front["zeta"]
    else:
        d = _d_from_gamma(gamma, n)
        out = sketch_and_factor(A, b, d, zeta, rng=rng, seed=seed)
    R, x = out["R"], out["x0"]
    t0 = time.perf_counter()
    inner, hists = [], []
    for _ in range(refinement_steps):
        r = b - _matvec(A, x)
        c = _trsv_upper(R, _rmatvec(A, r), trans=True)
        atol = EPS * np.linalg.norm(R @ x)
        h = [] if return_history else None
        dy, k = _cg_preconditioned_normal(A, R, c, rtol, atol, maxit, hist=h)
        hists.append(h)
        inner.append(k)
        x = x + _trsv_upper(R, dy)
    t1 = time.perf_counter()
    timings = dict(out["timings"], iterate=t1 - t0)
    timings["total"] = sum(timings.values())
    info = dict(method="SPIR", d=d, zeta=zeta, iters=sum(inner), inner_iters=inner,
                timings=timings)
    if return_history:
        info["cg_history"] = hists     # relative CG residual ||w_k||/||c|| per refinement step
    return x, info


# ----------------------------------------------------------------------------
# 4. CQRRPT (Alg. 6) and least squares via CQRRPT (Alg. 7)
# ----------------------------------------------------------------------------
def _tail_fro_norms(T):
    """t[l] = ||T[l:, l:]||_F for l = 0..n (t[n] = 0), via a reversed 2-D cumulative sum."""
    n = T.shape[1]
    sq = T[:n, :n] ** 2
    c = np.cumsum(np.cumsum(sq[::-1, ::-1], axis=0), axis=1)[::-1, ::-1]
    return np.sqrt(np.append(np.diag(c), 0.0))


def _diag_cond(Rd):
    """Cheap nondecreasing condition estimates of leading blocks: max|r_ii|/min|r_ii| over i<l."""
    dg = np.abs(Rd)
    return np.maximum.accumulate(dg) / np.minimum.accumulate(dg)


def cqrrpt(M, gamma: float = 1.25, zeta: int = 4, eps_tol: float = 100 * U_ROUND,
           rank_rule: str = "paper", stage1_rtol="paper", form_q: bool = True,
           rng=None, seed=None):
    """
    CQRRPT (Melnichenko et al.):  M[:, J] ~= Q_k R_k.

      1. S (d x m), d = ceil(gamma n);  M_sk = S M
      2. QRCP of the small sketch:  M_sk[:, J] = Q_sk R_sk      (LAPACK geqp3, Q_sk unused)
      3. rank k  (two-stage rule, see below)
      4. M_pre = M[:, J[:k]] R_sk[:k,:k]^{-1}                  (dtrsm, right side)
      5. G = M_pre^T M_pre  (dsyrk);  R_pre = chol(G)          (dpotrf)
      6. Q_k = M_pre R_pre^{-1}  (dtrsm);  R_k = R_pre R_sk[:k, :]

    Rank rule ('paper', Sec. 3.3):
      stage 1: k_o = min{l : ||R_sk[l:, l:]||_F <= u * max|R_sk|}; if Cholesky of the
               k_o-column Gram fails at column j, use k_o = j - 1.
      stage 2: k = max{l <= k_o : cond_est(R_pre[:l,:l]) <= sqrt(eps_tol/u)},
               cond_est = ratio of extreme diagonal magnitudes (the paper's cheap estimate).
    rank_rule='stage1' uses only stage 1 (useful if stage 2 truncates full-rank inputs).

    stage1_rtol: tolerance for stage 1, relative to max|R_sk|.
      'paper' -> u (as in the paper).  'numpy' -> max(d, n) * eps (numpy.matrix_rank style).
      float   -> that value.
      FINDING: with 'paper', a matrix that is rank deficient only up to rounding (e.g. A
      built with exactly-zero singular values, then rounded) is NOT detected: the trailing
      block of R_sk is a few u (not <= u), and preconditioning rescales those noise columns
      into well-conditioned ones, so neither Cholesky nor stage 2 catches it.  'numpy' does.

    Returns Q (m x k, or None if form_q=False), R_k (k x n), J (perm, length n), info.
    info carries R_sk, R_pre, M_pre so the LS solver can avoid forming Q.
    """
    rng = _rng(rng, seed)
    m, n = M.shape
    d = _d_from_gamma(gamma, n)
    t0 = time.perf_counter()
    S = sparse_sign(d, m, zeta, rng=rng)
    Msk = _apply_sketch(S, M)
    t1 = time.perf_counter()
    Rsk, J = sla.qr(Msk, mode="r", pivoting=True, check_finite=False)
    Rsk = np.triu(Rsk[:n, :n])
    # stage 1
    tails = _tail_fro_norms(Rsk)
    smax = np.abs(Rsk).max()
    if isinstance(stage1_rtol, str):
        tol1 = {"paper": U_ROUND, "numpy": max(d, n) * EPS}[stage1_rtol]
    else:
        tol1 = float(stage1_rtol)
    ko = int(np.argmax(tails <= tol1 * smax))      # first l with negligible tail
    ko = max(ko, 1)
    t2 = time.perf_counter()
    # precondition: M_pre = M[:, J[:ko]] Rsk[:ko,:ko]^{-1}
    Mk = M[:, J[:ko]]
    Mk = Mk.toarray() if sp.issparse(Mk) else Mk
    Mpre = np.asfortranarray(Mk, dtype=np.float64)
    Mpre = _blas.dtrsm(1.0, Rsk[:ko, :ko], Mpre, side=1, lower=0, overwrite_b=1)
    G = _blas.dsyrk(1.0, Mpre, trans=1)              # upper triangle of Mpre^T Mpre
    Rpre, info_chol = _lapack.dpotrf(G, lower=0, clean=1, overwrite_a=1)
    if info_chol > 0:                                # Cholesky broke at column info_chol
        ko = max(info_chol - 1, 1)
        Mpre = np.asfortranarray(Mpre[:, :ko])
        G = _blas.dsyrk(1.0, Mpre, trans=1)
        Rpre, info_chol = _lapack.dpotrf(G, lower=0, clean=1, overwrite_a=1)
        if info_chol > 0:
            raise np.linalg.LinAlgError("CQRRPT: Cholesky failed after rank reduction")
    Rpre = np.triu(Rpre)
    # stage 2
    if rank_rule == "paper":
        ok = _diag_cond(np.diag(Rpre)) <= np.sqrt(eps_tol / U_ROUND)
        k = int(np.nonzero(ok)[0].max()) + 1 if ok.any() else 1
    elif rank_rule == "stage1":
        k = ko
    else:
        raise ValueError(rank_rule)
    Rpre_k = Rpre[:k, :k]
    t3 = time.perf_counter()
    Q = None
    if form_q:
        Q = _blas.dtrsm(1.0, Rpre_k, np.asfortranarray(Mpre[:, :k]), side=1, lower=0)
    Rk = Rpre_k @ Rsk[:k, :]
    t4 = time.perf_counter()
    info = dict(method="CQRRPT", d=d, zeta=zeta, rank=k, k_stage1=ko,
                Rsk=Rsk, Rpre=Rpre_k, Mpre=Mpre[:, :k],
                timings=dict(sketch=t1 - t0, qrcp=t2 - t1, precond_chol=t3 - t2,
                             form_q=t4 - t3))
    info["timings"]["total"] = sum(info["timings"].values())
    return Q, Rk, J, info


def cqrrpt_lstsq(A, b, gamma: float = 1.25, zeta: int = 4, rank_rule: str = "paper",
                 stage1_rtol="numpy", form_q: bool = False, refine: bool = False,
                 rng=None, seed=None):
    """
    Least squares via CQRRPT (our addition -- the paper only computes the factorization).

    With M_pre = Q R_pre  and  A[:, J[:k]] = M_pre R_sk[:k,:k]:
        Q^T b = R_pre^{-T} (M_pre^T b)          (form_q=False: avoids the 3rd m x n BLAS-3 op)
        y     = R_sk[:k,:k]^{-1} R_pre^{-1} Q^T b
        x[J[:k]] = y,  x[J[k:]] = 0              (basic solution if k < n; not minimum norm)
    form_q=True uses the explicit Q (as the paper's factorization would).
    refine=True adds one step of iterative refinement with the same factors (experimental).
    stage1_rtol defaults to 'numpy' here (see cqrrpt docstring for why 'paper' misses
    rank deficiency that is exact only up to rounding).
    """
    m, n = A.shape
    Q, Rk, J, info = cqrrpt(A, gamma=gamma, zeta=zeta, rank_rule=rank_rule,
                            stage1_rtol=stage1_rtol, form_q=form_q, rng=rng, seed=seed)
    k, Rsk, Rpre, Mpre = info["rank"], info["Rsk"], info["Rpre"], info["Mpre"]
    Rsk_k = Rsk[:k, :k]
    t0 = time.perf_counter()

    def solve(rhs):
        z = Q.T @ rhs if form_q else _trsv_upper(Rpre, Mpre.T @ rhs, trans=True)
        y = _trsv_upper(Rsk_k, _trsv_upper(Rpre, z))
        x = np.zeros(n)
        x[J[:k]] = y
        return x

    x = solve(b)
    if refine:
        x = x + solve(b - _matvec(A, x))
    info["timings"]["solve"] = time.perf_counter() - t0
    info["timings"]["total"] += info["timings"]["solve"]
    info["method"] = "CQRRPT-LS"
    info["iters"] = 0
    for key in ("Rsk", "Rpre", "Mpre"):     # drop big arrays from the returned info
        info.pop(key)
    return x, info


# ----------------------------------------------------------------------------
# Classical baselines
# ----------------------------------------------------------------------------
def qr_lstsq(A, b):
    """Householder QR least squares (LAPACK dgels). Backward stable reference."""
    A = A.toarray() if sp.issparse(A) else A
    m, n = A.shape
    # Query the optimal workspace: scipy's default lwork is the LAPACK *minimum*, which
    # forces the unblocked (BLAS-2) Householder path and makes dgels ~2-3x slower.
    t0 = time.perf_counter()                      # the copy is counted: every method leaves A intact
    work, _ = _lapack.dgels_lwork(m, n, 1)
    Af = np.array(A, order="F", copy=True)
    _, x, info = _lapack.dgels(Af, b.copy(), lwork=int(work), overwrite_a=1, overwrite_b=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dgels info={info}")
    t = time.perf_counter() - t0
    return x[:n].copy(), dict(method="QR (dgels)", iters=0, timings=dict(total=t))


def svd_lstsq(A, b):
    """SVD least squares (numpy.linalg.lstsq -> LAPACK gelsd)."""
    A = A.toarray() if sp.issparse(A) else A
    t0 = time.perf_counter()
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x, dict(method="SVD (gelsd)", iters=0, timings=dict(total=time.perf_counter() - t0))


def qrcp_lstsq(A, b):
    """Pivoted-QR least squares (scipy gelsy) -- deterministic analogue of CQRRPT-LS."""
    A = A.toarray() if sp.issparse(A) else A
    t0 = time.perf_counter()
    x = sla.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]
    return x, dict(method="QRCP (gelsy)", iters=0, timings=dict(total=time.perf_counter() - t0))


# ----------------------------------------------------------------------------
# Error metrics
# ----------------------------------------------------------------------------
def forward_error(x, x_true):
    """||x - x*|| / ||x*||."""
    return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)


def residual_suboptimality(A, b, x, r_true_norm):
    """(||b - A x|| - ||r*||) / ||r*||.  Simple form; suffers cancellation when ||r*|| is
    small relative to ||b|| -- experiments.rs_exact is the cancellation-free version."""
    return (np.linalg.norm(b - _matvec(A, x)) - r_true_norm) / r_true_norm


def backward_error_kw(A, b, x, svd=None):
    """
    Karlson-Walden estimate of the normwise backward error (perturbations in A only),
    divided by ||A||_F:
        BE(x) ~= || (A^T A + phi^2 I)^{-1/2} A^T r || / ||x||,   phi = ||r||/||x||,  r = b - A x.
    Known to be within a small constant factor of the exact backward error
    (Karlson & Walden 1997; Grcar).  Computed stably from a thin SVD of A:
        (A^T A + phi^2 I)^{-1/2} A^T r = V diag(s / sqrt(s^2 + phi^2)) U^T r.
    Cost O(mn^2): pass a precomputed `svd=(U, s, Vt)` when evaluating many x's.
    Householder QR gives values ~ u; a backward stable method should match that.
    NOTE: double-check this formula against Epperly-Meier-Nakatsukasa Sec. 4 / Higham
    ASNA Sec. 20.7 before quoting it in the report.
    """
    A_d = A.toarray() if sp.issparse(A) else A
    if svd is None:
        svd = np.linalg.svd(A_d, full_matrices=False)
    Uq, s, _ = svd
    r = b - A_d @ x
    nx = np.linalg.norm(x)
    phi = np.linalg.norm(r) / nx
    v = (s / np.sqrt(s ** 2 + phi ** 2)) * (Uq.T @ r)
    return np.linalg.norm(v) / nx / np.linalg.norm(s)    # ||A||_F = ||s||_2
