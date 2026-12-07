"""
adaptive.py -- adaptive_lstsq: an mldivide-style polyalgorithm for  min ||B - A X||_F.

MATLAB's  A \\ b  inspects A (shape, sparsity, symmetry, triangularity, ...) and dispatches
to a specialised LAPACK / SuiteSparse solver.  adaptive_lstsq does the same for the tall
least-squares solvers in randls.py.  It inspects A and B, checks a cheap probe when one is
needed, chooses a solver, and then checks the answer before returning it.

FLOWCHART  (node ids are recorded in info["path"])
---------------------------------------------------
    [inspect] m, n, k = #RHS, sparse?, nnz/density
        |
    (N1) tall enough to sketch?  m >= TALL_RATIO*n  and  m*n^2 > SMALL_WORK
        |-- no  --> QRCP (LAPACK gelsy)                     rank-revealing, deterministic
        |                                                  (MATLAB: QR solver for rectangular A)
    (N2) min_norm=True ?
        |-- yes --> SVD (LAPACK gelsd)                      minimum-norm solution
        |
    (N3) low accuracy requested?  tol >= LOW_ACC_TOL  and the sketch for tol is << m
        |-- yes --> SKETCH-AND-SOLVE, d = (1 + 1/tol) n    residual within (1+tol) of optimal
        |
    (N4) cost model (calibrated once per machine) ranks the accurate candidates:
        |      CQRRPT-LS   (dense BLAS-3: densifies sparse A; cost ~ m n^2, ~ independent of k)
        |      SPIR(gamma) (matvecs only: cost ~ iters(gamma) * nnz * k; best gamma chosen)
        |      QR (dgels)
        |   memory guard: CQRRPT-LS / QR need a dense m x n copy; dropped if it does not fit.
        |
        |-- CQRRPT-LS cheapest --> CQRRPT-LS (zeta=8)      reveals rank itself
        |-- QR cheapest        --> QR (dgels)
        |-- SPIR cheapest      --> (N5) probe: sketch + QR of [SA SB] (reused by SPIR)
        |                               rcond(R) <= RANK_RCOND ?   (numerically rank deficient
        |                                                         or kappa*u not << 1)
        |                               |-- yes --> CQRRPT-LS     (MATLAB: "rank deficient" warning)
        |                               |-- no  --> SPIR, reusing the probe sketch
        |
    (N6) certificate on the returned X (all accurate paths):
             rho = max_j ||A^T r_j|| / (||A||_F (||A||_F ||x_j|| + ||r_j||))
         a backward stable solution has rho = O(u).  If rho > CERT_TOL, the randomized answer
         is rejected and the problem is re-solved by QRCP (gelsy)  [catches bad sketches,
         e.g. coherent A with too few nonzeros per sketch column].

Design choices (all backed by experiments; see VALIDATION.md and benchmarks.py):
  * zeta = 8 everywhere: sparse sketches with zeta < 8 lose directions of coherent matrices
    (benchmarks.py coherent).  On dense A, zeta=8 instead of 4 costs CQRRPT about 10-20%.
  * Iterative sketching with momentum is never selected automatically.  Its iterations
    cost the same as SPIR's (two passes over A), it needs as many or more of them, and it is
    only forward stable (backward error ~1e-12 on hard problems).  It also diverges when the
    sketch is poor (coherent A, small zeta).  It is still available as method="momentum".
  * Rank-deficient A: CQRRPT-LS returns a *basic* solution (n - rank entries are zero),
    like MATLAB's A\\b for rectangular rank-deficient A.  Use min_norm=True for the
    minimum-norm solution.
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.linalg import blas as _blas
from scipy.linalg import lapack as _lapack

import randls as rl

# ---------------------------------------------------------------------------------------
# Flowchart thresholds
# ---------------------------------------------------------------------------------------
TALL_RATIO = 4          # N1: m >= 4n, otherwise the sketch is not much smaller than A
SMALL_WORK = 1e6        # N1: m*n^2 below this -> fixed overheads dominate; use LAPACK
LOW_ACC_TOL = 1e-2      # N3: residual tolerance at or above which sketch-and-solve is enough
SAS_MAX_FRAC = 0.25     # N3: SAS only if its sketch d = (1+1/tol) n is <= m/4
SPIR_GAMMAS = (2, 3, 4, 6, 8, 12, 16)   # N4: SPIR sketch sizes d = gamma*n considered
MEM_FRACTION = 0.25     # N4: a dense m x n copy may use at most this fraction of RAM
ZETA = 8                # nonzeros per sketch column for every randomized path
CERT_TOL = 100 * rl.U_ROUND   # N6: stable solvers measure <= 3e-16 (40x margin); failures >= 1e-13

U = rl.U_ROUND
_PROFILE = None
PROFILE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".adaptive_profile.json")


# ---------------------------------------------------------------------------------------
# Machine profile (for the cost model at N4)
# ---------------------------------------------------------------------------------------
def _best(f, reps=3):
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return max(min(ts), 1e-7)


def _profile_key():
    import platform
    return f"{platform.machine()}|{os.cpu_count()}|np{np.__version__}|sp{__import__('scipy').__version__}"


def machine_profile(refresh: bool = False, save: bool = True) -> dict:
    """
    Kernel rates of this machine, measured through the same code paths the solvers use
    (thread pools included), at several sizes, because rates depend on size: BLAS-3
    throughput grows with n, and threaded sparse kernels have a fixed overhead.

    Rates are tables {size: flop/s} (interpolated log-log by the cost model); sparse
    kernels are fitted as  time = overhead + work / rate.  Takes a few seconds; cached in
    memory and in .adaptive_profile.json (keyed by CPU / numpy / scipy) unless refresh=True.
    """
    global _PROFILE
    import json
    if _PROFILE is not None and not refresh:
        return _PROFILE
    if not refresh and os.path.exists(PROFILE_FILE):
        try:
            with open(PROFILE_FILE) as f:
                d = json.load(f)
            if d.get("key") == _profile_key():
                _PROFILE = d
                return d
        except (OSError, ValueError):
            pass
    rng = np.random.default_rng(12345)
    P = {"key": _profile_key()}
    # ---- dense: one 16384 x 1024 column-major matrix; leading columns give smaller n ----
    m0, N = 16384, 1024
    A0 = np.asfortranarray(rng.standard_normal((m0, N)))
    for name in ("syrk", "trsm", "dgels", "small_qr", "qrcp", "trsv"):
        P[name] = {}
    for n in (64, 256, 1024):
        A = A0[:, :n]
        T = np.triu(rng.standard_normal((n, n))) + n * np.eye(n)
        v = rng.standard_normal(n)
        P["syrk"][n] = m0 * n * n / _best(lambda: _blas.dsyrk(1.0, A, trans=1))
        P["trsm"][n] = m0 * n * n / _best(lambda: _blas.dtrsm(1.0, T, A, side=1, lower=0))
        mq = m0 if n < 1024 else 8192
        Aq = np.asfortranarray(A0[:mq, :n])
        bq = rng.standard_normal(mq)
        P["dgels"][n] = (2 * mq * n * n - 2 * n ** 3 / 3) / _best(lambda: rl.qr_lstsq(Aq, bq), reps=2)
        Y = np.asfortranarray(rng.standard_normal((3 * n, n)))
        P["small_qr"][n] = (6 * n ** 3 - 2 * n ** 3 / 3) / _best(lambda: sla.qr(Y, mode="r", check_finite=False))
        Yp = rng.standard_normal((int(1.25 * n), n))
        P["qrcp"][n] = (2.5 * n ** 3 - 2 * n ** 3 / 3) / _best(
            lambda: sla.qr(Yp, mode="r", pivoting=True, check_finite=False))
        P["trsv"][n] = n * n / _best(lambda: sla.solve_triangular(T, v, check_finite=False), reps=10)
    v, r = rng.standard_normal(N), rng.standard_normal(m0)
    P["stream"] = 2 * 8 * m0 * N / _best(lambda: (A0 @ v, A0.T @ r))          # bytes/s
    P["gemm_thin"] = {1: P["stream"] / 4}
    for k in (8, 32):
        X = rng.standard_normal((N, k))
        P["gemm_thin"][k] = 4 * m0 * N * k / _best(lambda: A0.T @ (A0 @ X))
    perm = rng.permutation(N)
    P["copy"] = 8 * m0 * N / _best(lambda: np.asfortranarray(A0[:, perm]))
    S = rl.sparse_sign(4 * N, m0, ZETA, seed=0)
    P["sketch_dense"] = 2 * ZETA * m0 * N / _best(lambda: rl._apply_sketch(S, A0))
    ms = 2 ** 19
    P["build"] = ms * ZETA / _best(lambda: rl.sparse_sign(4 * N, ms, ZETA, seed=0))
    del A0
    # ---- sparse: CSR with 4 and 16 nonzeros per row (fit overhead + rate) ----
    S2 = rl.sparse_sign(3 * N, ms, ZETA, seed=0)
    pts = {"spmv": [], "sketch_sparse": []}
    for per_row in (4, 16):
        nnz = ms * per_row
        As = sp.csr_matrix((rng.standard_normal(nnz), rng.integers(0, N, nnz),
                            np.arange(0, nnz + 1, per_row)), shape=(ms, N))
        op = rl.as_operator(As, min_nnz=0)
        xs, rs = rng.standard_normal(N), rng.standard_normal(ms)
        pts["spmv"].append((4 * nnz, _best(lambda: (rl._matvec(op, xs), rl._rmatvec(op, rs)))))
        pts["sketch_sparse"].append((2 * ZETA * nnz, _best(lambda: rl._apply_sketch(S2, As), reps=2)))
        if per_row == 16:
            P["spmm"] = {}
            for k in (8, 32):
                Xs = rng.standard_normal((N, k))
                Rs = rng.standard_normal((ms, k))
                P["spmm"][k] = 4 * nnz * k / _best(lambda: (rl._matvec(op, Xs), rl._rmatvec(op, Rs)))
            P["densify"] = 8 * ms * N / _best(lambda: As.toarray(), reps=1)
    for name, ((w1, t1), (w2, t2)) in pts.items():
        rate = (w2 - w1) / max(t2 - t1, 1e-9)
        P[name] = rate
        P[name + "_overhead"] = max(t1 - w1 / rate, 0.0)
    P["spmm"][1] = P["spmv"]
    P = {k: ({int(a): b for a, b in v.items()} if isinstance(v, dict) else v) for k, v in P.items()}
    if save:
        try:
            with open(PROFILE_FILE, "w") as f:
                json.dump(P, f, indent=1)
        except OSError:
            pass
    _PROFILE = json.loads(json.dumps(P))          # same str keys as when loaded from disk
    return _PROFILE


def _rate(table, x):
    """Log-log interpolation in a {size: rate} table, flat outside the measured range."""
    xs = np.array(sorted(table, key=float), dtype=float)
    ys = np.array([table[k] for k in sorted(table, key=float)], dtype=float)
    return float(np.exp(np.interp(np.log(max(x, 1)), np.log(xs), np.log(ys))))


def _ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 * 2 ** 30


def spir_iterations(gamma: float) -> float:
    """Predicted total CG iterations (2 refinement steps) for d = gamma*n: CG contracts
    by ~eta = 1/sqrt(gamma) per step (validated in VALIDATION.md); step 1 needs
    log(u)/log(eta) steps, step 2 ~10% more."""
    return 1.1 * np.log(U) / np.log(1 / np.sqrt(gamma)) + 2


def predict_costs(m, n, k, nnz, sparse, P=None, gammas=SPIR_GAMMAS):
    """
    Predicted wall-clock seconds of each candidate, from flop / byte counts and the
    machine profile.  Returns {name: seconds} with SPIR's best gamma as "SPIR" plus the
    chosen gamma under "_spir_gamma".
    """
    P = P or machine_profile()
    nnz = nnz if sparse else m * n
    build = m * ZETA / P["build"]
    if sparse:
        sketch = build + P["sketch_sparse_overhead"] + 2 * ZETA * nnz / P["sketch_sparse"]
    else:
        sketch = build + 2 * ZETA * m * n / P["sketch_dense"]

    def qr_small(d, c):                       # Householder R of a d x c sketch
        return (2 * d * c * c - 2 * c ** 3 / 3) / _rate(P["small_qr"], c)

    if sparse:      # one CG step: A^T (A P) with k columns
        per = P["spmv_overhead"] + 4 * nnz * k / _rate(P["spmm"], k)
    else:
        per = 4 * m * n * k / _rate(P["gemm_thin"], k)
    tri = 2 * n * n * k / (_rate(P["trsv"], n) if k == 1 else _rate(P["trsm"], n))
    spir = {g: sketch + qr_small(int(np.ceil(g * n)), n + k) + (spir_iterations(g) + 2) * (per + tri)
            for g in gammas if g * n < m}
    out = {}
    if spir:
        g = min(spir, key=spir.get)
        out["SPIR"], out["_spir_gamma"] = spir[g], g
    d = int(np.ceil(1.25 * n))
    dense_copy = 8 * m * n / (P["densify"] if sparse else P["copy"])
    solve = 2 * m * n * k / _rate(P["gemm_thin"], k)
    out["CQRRPT-LS"] = (sketch + (2 * d * n * n - 2 * n ** 3 / 3) / _rate(P["qrcp"], n) + dense_copy
                        + m * n * n / _rate(P["trsm"], n) + m * n * n / _rate(P["syrk"], n) + solve)
    out["QR"] = (dense_copy + (2 * m * n * n - 2 * n ** 3 / 3) / _rate(P["dgels"], n)
                 + 4 * m * n * k / _rate(P["gemm_thin"], k))
    return out


# ---------------------------------------------------------------------------------------
# Certificate (N6)
# ---------------------------------------------------------------------------------------
def certificate(A, B, X, normA_F=None):
    """
    rho = max_j ||A^T r_j|| / (||A||_F (||A||_F ||x_j|| + ||r_j||)),  r_j = b_j - A x_j.
    If x is the exact LS solution of (A + E, b) with ||E|| <= eps ||A||, then
    A^T r = -E^T r + A^T E x + O(eps^2), so rho <= ~eps.  So rho = O(u) is necessary for
    backward stability, and a large rho flags a wrong answer.  Cost: two passes over A.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return _certificate(A, B, X, normA_F)


def _certificate(A, B, X, normA_F):
    Aop = rl.as_operator(A)
    if normA_F is None:
        normA_F = sp.linalg.norm(A) if sp.issparse(A) else np.linalg.norm(A)
    R = B - rl._matvec(Aop, X)
    G = rl._rmatvec(Aop, R)
    num = np.linalg.norm(np.reshape(G, (G.shape[0], -1)), axis=0)
    den = normA_F * (normA_F * np.linalg.norm(np.reshape(X, (X.shape[0], -1)), axis=0)
                     + np.linalg.norm(np.reshape(R, (R.shape[0], -1)), axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(den > 0, num / den, np.where(num > 0, np.inf, 0.0))
    return float(np.max(rho)) if np.all(np.isfinite(X)) else np.inf


# ---------------------------------------------------------------------------------------
# The polyalgorithm
# ---------------------------------------------------------------------------------------
def _qrcp(A, B):
    A = A.toarray() if sp.issparse(A) else A
    # numpy-style rank tolerance: gelsy's default (eps) misses rank deficiency that holds
    # only up to rounding (VALIDATION.md, CQRRPT finding 2)
    x = sla.lstsq(A, B, cond=max(A.shape) * rl.EPS, lapack_driver="gelsy", check_finite=False)
    return x[0], dict(method="QRCP (gelsy)", rank=int(x[2]))


def _svd(A, B):
    A = A.toarray() if sp.issparse(A) else A
    x = np.linalg.lstsq(A, B, rcond=None)
    return x[0], dict(method="SVD (gelsd)", rank=int(x[2]))


def adaptive_lstsq(A, b, tol: float | None = None, min_norm: bool = False,
                   method: str = "auto", check: bool = True, seed=None, rng=None,
                   verbose: bool = False):
    """
    Solve min ||b - A x||_2 (b of shape (m,)) or min ||B - A X||_F (B of shape (m, k))
    by inspecting the problem and dispatching to the best solver (see module flowchart).

    Parameters
    ----------
    A        dense ndarray or scipy.sparse matrix, m x n.
    b        (m,) or (m, k).
    tol      None (default) = full accuracy (backward stable answer).  A float requests a
             residual within a factor (1 + tol) of optimal, ||b - A x|| <= (1+tol) ||r*||,
             which allows sketch-and-solve when tol >= LOW_ACC_TOL.
    min_norm True -> minimum-norm solution (SVD), which matters only for rank-deficient A.
    method   "auto" (flowchart) or force one of: "qr", "qrcp", "svd", "sas", "spir",
             "momentum", "cqrrpt".
    check    run the certificate (N6) and fall back to QRCP if it fails.
    verbose  print the path taken.

    Returns
    -------
    x, info  info["method"] (solver used), info["path"] (flowchart nodes visited),
             info["costs"] (cost model predictions, s), info["cert"], info["rank"] if known,
             info["time"] (wall-clock incl. inspection and certificate), info["solver_info"].
    """
    t_start = time.perf_counter()
    rng = rl._rng(rng, seed)
    if not sp.issparse(A):
        A = np.asarray(A, dtype=np.float64)
        if A.ndim != 2:
            raise ValueError("A must be 2-D")
    B = np.asarray(b, dtype=np.float64)
    m, n = A.shape
    if B.shape[0] != m:
        raise ValueError(f"b has {B.shape[0]} rows, A has {m}")
    k = 1 if B.ndim == 1 else B.shape[1]
    sparse = sp.issparse(A)
    nnz = A.nnz if sparse else m * n
    path, costs, extra = [], {}, {}
    inspect = dict(m=m, n=n, k=k, sparse=sparse, density=nnz / (m * n))

    def finish(x, sinfo, name):
        info = dict(method=name, path=path, costs=costs, inspect=inspect, solver_info=sinfo, **extra)
        if "rank" in sinfo:
            info["rank"] = sinfo["rank"]
        if check and name != "SAS" and method == "auto":
            info["cert"] = certificate(A, B, x)
            if not info["cert"] <= CERT_TOL:          # NaN fails too
                path.append(f"N6: certificate {info['cert']:.1e} > {CERT_TOL:.0e} -> fallback QRCP")
                warnings.warn(f"adaptive_lstsq: {name} failed the certificate "
                              f"(rho={info['cert']:.1e}); re-solving with QRCP.", RuntimeWarning, 3)
                x, sinfo = _qrcp(A, B)
                info.update(method="QRCP (gelsy) [fallback]", solver_info=sinfo, rank=sinfo["rank"],
                            cert=certificate(A, B, x))
            else:
                path.append(f"N6: certificate {info['cert']:.1e} ok")
        r = info.get("rank")
        if r is not None and r < n and not min_norm:
            warnings.warn(f"adaptive_lstsq: rank deficient, rank = {r} < n = {n}; "
                          "returning a basic solution (min_norm=True for the minimum-norm one).",
                          RuntimeWarning, 3)
        info["time"] = time.perf_counter() - t_start
        if verbose:
            print(f"adaptive_lstsq -> {info['method']}\n  " + "\n  ".join(path))
        return x, info

    # ---- forced method (bypasses the flowchart) ----
    if method != "auto":
        forced = {
            "qr": lambda: rl.qr_lstsq(A, B), "qrcp": lambda: _qrcp(A, B),
            "svd": lambda: _svd(A, B),
            "sas": lambda: rl.sas(A, B, gamma=1 + 1 / (tol or 0.1), zeta=ZETA, rng=rng),
            "spir": lambda: rl.spir(A, B, gamma=12, zeta=ZETA, rng=rng),
            "momentum": lambda: rl.iterative_sketch(A, B, zeta=ZETA, rng=rng),
            "cqrrpt": lambda: rl.cqrrpt_lstsq(A, B, zeta=ZETA, rng=rng),
        }[method]
        x, sinfo = forced()
        path.append(f"forced method={method}")
        return finish(x, sinfo, sinfo["method"])

    # ---- N1: tall enough to be worth sketching? ----
    if m < TALL_RATIO * n or m * n * n <= SMALL_WORK:
        path.append(f"N1: not tall/large enough (m={m}, n={n}) -> QRCP")
        x, sinfo = _qrcp(A, B)
        return finish(x, sinfo, sinfo["method"])
    path.append("N1: tall")

    # ---- N2: minimum-norm solution requested ----
    if min_norm:
        path.append("N2: min_norm -> SVD")
        x, sinfo = _svd(A, B)
        return finish(x, sinfo, sinfo["method"])

    # ---- N3: low accuracy is enough -> sketch-and-solve ----
    if tol is not None and tol >= LOW_ACC_TOL:
        gamma = 1.0 + 1.0 / tol            # Gaussian theory: E[RS] ~ n / (2 (d - n)) <= tol / 2
        if gamma * n <= SAS_MAX_FRAC * m:
            path.append(f"N3: tol={tol:g} -> SAS (gamma={gamma:.1f})")
            x, sinfo = rl.sas(A, B, gamma=gamma, zeta=ZETA, rng=rng)
            return finish(x, sinfo, "SAS")
        path.append(f"N3: tol={tol:g} but its sketch ({gamma:.0f}n) is not << m")
    else:
        path.append("N3: full accuracy")

    # ---- N4: cost model ----
    costs.update(predict_costs(m, n, k, nnz, sparse))
    gamma = costs.pop("_spir_gamma", None)
    cand = {c: costs[c] for c in ("SPIR", "CQRRPT-LS", "QR") if c in costs}
    if 8 * m * n > MEM_FRACTION * _ram_bytes():
        cand.pop("CQRRPT-LS", None)
        cand.pop("QR", None)
        path.append("N4: dense m x n copy does not fit in memory -> dense methods excluded")
    choice = min(cand, key=cand.get)
    path.append("N4: predicted " + ", ".join(f"{c} {t * 1e3:.0f} ms" for c, t in cand.items())
                + f" -> {choice}" + (f" (gamma={gamma})" if choice == "SPIR" else ""))

    if choice == "QR":
        x, sinfo = rl.qr_lstsq(A, B)
        return finish(x, sinfo, sinfo["method"])
    if choice == "CQRRPT-LS":
        x, sinfo = rl.cqrrpt_lstsq(A, B, zeta=ZETA, rng=rng)
        return finish(x, sinfo, "CQRRPT-LS")

    # ---- N5: probe sketch (reused by SPIR): rank / conditioning check ----
    d = int(np.ceil(gamma * n))
    probe = rl.sketch_and_factor(A, B, d, ZETA, rng=rng, warn=False)
    rcond = _lapack.dtrcon(probe["R"], norm="1", uplo="U", diag="N")[0]
    extra["rcond_est"] = float(rcond)
    rank_rcond = max(d, n) * rl.EPS
    if not np.isfinite(rcond) or rcond <= rank_rcond:
        path.append(f"N5: rcond(R) = {rcond:.1e} <= {rank_rcond:.1e} (rank deficient / kappa*u ~ 1)"
                    " -> CQRRPT-LS")
        x, sinfo = rl.cqrrpt_lstsq(A, B, zeta=ZETA, rng=rng)
        return finish(x, sinfo, "CQRRPT-LS")
    path.append(f"N5: rcond(R) = {rcond:.1e} ok -> SPIR (gamma={gamma}, sketch reused)")
    x, sinfo = rl.spir(A, B, sketch=probe)
    return finish(x, sinfo, "SPIR")


__all__ = ["adaptive_lstsq", "machine_profile", "predict_costs", "certificate", "spir_iterations"]
