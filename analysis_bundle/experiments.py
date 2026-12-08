"""
experiments.py -- test problems, accuracy checks, and a timing check for randls.py.

Usage:
    python experiments.py accuracy      # small problems, all error metrics (needs an SVD of A)
    python experiments.py rank          # rank-deficient problem: who survives
    python experiments.py timing        # larger problem, wall-clock vs LAPACK
    python experiments.py all

For timing, fix the BLAS thread count first, e.g.  OMP_NUM_THREADS=1 python experiments.py timing
(or the script uses threadpoolctl if installed; see THREADS below).
"""

from __future__ import annotations

import sys
import time

import numpy as np

import randls as rl

THREADS = None   # e.g. 1 to force single-threaded BLAS (threadpoolctl) AND sketch application


# ----------------------------------------------------------------------------
# Test problems
# ----------------------------------------------------------------------------
def random_ls_problem(m, n, cond=1e8, resid=1e-4, coherent=False, rank=None, seed=0):
    """
    A = U diag(sigma) V^T with prescribed singular values (log-spaced from 1 to 1/cond),
    x* a random unit vector, r* orthogonal to range(A) with ||r*|| = resid, b = A x* + r*.
    (Same construction as Epperly's random_ls_problem / Fig. 1 of the SPIR paper.)

    coherent=True: U is close to [I_n; 0] (n rows carry all the leverage), the hard case
                   for uniform/sparse sketches with small zeta.
    rank=k:        sigma_{k+1..n} = 0 (exactly rank deficient); x* is then the min-norm sol.
    Returns A, b, x_true, r_true_norm.
    """
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((m, n))
    if coherent:
        G *= 1e-6
        G[:n, :n] += np.eye(n)
    U, _ = np.linalg.qr(G)
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -np.log10(cond), n)
    if rank is not None:
        s[rank:] = 0.0
    A = np.asfortranarray((U * s) @ V.T)      # column-major: LAPACK's native layout (see timing notes)
    x = rng.standard_normal(n)
    if rank is not None:                       # keep x* in the row space -> min-norm solution
        x = V[:, :rank] @ (V[:, :rank].T @ x)
    x /= np.linalg.norm(x)
    g = rng.standard_normal(m)
    r = g - U @ (U.T @ g)
    r *= resid / np.linalg.norm(r)
    b = A @ x + r
    return A, b, x, resid


def exact_reference(A, b, extra_bits=128):
    """
    The exact least-squares solution of the *stored* floating-point (A, b), to ~30+ digits.

    Why: random_ls_problem's x_true is the solution of the problem *before* A and b are
    rounded to double.  Rounding moves the solution by ~ u*(kappa + kappa^2 ||r||/(||A|| ||x||)),
    which on hard problems (kappa=1e10, ||r||=1e-3) is ~0.1 -- as big as the errors we want
    to measure.  Every double is an exact binary rational, so we form A^T A and A^T b
    EXACTLY with Python integers, then solve the (n x n) normal equations in multiprecision
    (mpmath, precision chosen so the conversion is exact; solve error ~ 2^-extra_bits kappa^2).
    Cost: O(mn^2) Python-int operations: ~1.5 s at m*n^2 = 1e7; use `reference` for large problems.
    """
    import mpmath
    Ab = np.column_stack([np.asarray(A, dtype=float), np.asarray(b, dtype=float)])
    mant, expo = np.frexp(Ab)                       # Ab = mant * 2^expo, |mant| in [0.5, 1)
    M = (mant * 2.0 ** 53).astype(np.int64)         # exact integer mantissas
    E = (expo - 53).astype(np.int64)                # Ab = M * 2^E exactly
    E = np.where(M == 0, E.max(), E)                # zeros must not drag the column scale down
    Emin = E.min(axis=0)                            # per-column common exponent
    N = M.astype(object) * (2 ** (E - Emin)).astype(object) if (E - Emin).max() < 62 else \
        np.vectorize(lambda mi, s: int(mi) << int(s), otypes=[object])(M, E - Emin)
    Gi = N.T @ N                                    # exact integers: (A^T A | A^T b) scaled
    n = Ab.shape[1] - 1
    bits = max(int(abs(v)).bit_length() for v in Gi.ravel())
    with mpmath.workprec(bits + extra_bits):
        scale = [mpmath.ldexp(1, int(e)) for e in Emin]
        G = mpmath.matrix(n, n)
        c = mpmath.matrix(n, 1)
        for j in range(n):
            c[j] = mpmath.mpf(Gi[j, n]) * scale[j] * scale[n]
            for k in range(n):
                G[j, k] = mpmath.mpf(Gi[j, k]) * scale[j] * scale[k]
        x = mpmath.lu_solve(G, c)
        return np.array([float(x[i]) for i in range(n)])


def refined_reference(A, b, steps=6):
    """
    Cheaper reference for large problems: Bjorck augmented-system iterative refinement,
    residuals in 80-bit long double, corrections from a double-precision QR.
    Accurate to ~ u_ld * (kappa + kappa^2 ||r||) with u_ld ~ 5e-20; validated against
    exact_reference (validation/v1_metrics.py).  Use exact_reference when that bound is
    not small (e.g. kappa=1e10 with a large residual).
    """
    import scipy.linalg as sla
    LD = np.longdouble
    Q, R = np.linalg.qr(A)
    AL, bL = A.astype(LD), b.astype(LD)
    x = sla.solve_triangular(R, Q.T @ b).astype(LD)
    r = bL - AL @ x
    for _ in range(steps):
        f = (bL - r - AL @ x).astype(float)
        g = (-(AL.T @ r)).astype(float)
        a = sla.solve_triangular(R, g, trans="T")
        d = Q.T @ f
        x += sla.solve_triangular(R, d - a).astype(LD)
        r += (f - Q @ (d - a)).astype(LD)
    return x.astype(float)


def reference(A, b, cond, resid_rel):
    """exact_reference when affordable (m n^2 <= 2e8) or when long double is not accurate
    enough; otherwise refined_reference."""
    m, n = A.shape
    if m * n * n <= 2e8 or 5.4e-20 * (cond + cond ** 2 * resid_rel) > 1e-6:
        return exact_reference(A, b)
    return refined_reference(A, b)


def fe_scale(cond, resid_rel):
    """Conditioning scale of the forward error for a backward stable solver:
       u * (kappa + kappa^2 * ||r*|| / (||A|| ||x*||))   (Higham ASNA Thm 20.1, up to constants)."""
    return rl.U_ROUND * (cond + cond ** 2 * resid_rel)


SOLVERS = {
    "QR (dgels)":      lambda A, b, s: rl.qr_lstsq(A, b),
    "SVD (gelsd)":     lambda A, b, s: rl.svd_lstsq(A, b),
    "SAS":             lambda A, b, s: rl.sas(A, b, seed=s),
    "IS-momentum":     lambda A, b, s: rl.iterative_sketch(A, b, seed=s),
    "SPIR":            lambda A, b, s: rl.spir(A, b, seed=s),
    "CQRRPT-LS":       lambda A, b, s: rl.cqrrpt_lstsq(A, b, seed=s),
}
SOLVERS_ALL = dict(SOLVERS, **{"QRCP (gelsy)": lambda A, b, s: rl.qrcp_lstsq(A, b)})


def _limit_threads(threads):
    """Apply the same thread budget to BLAS (threadpoolctl) and to the sketch (randls)."""
    rl.SKETCH_THREADS = threads
    if threads is None:
        return None
    from threadpoolctl import threadpool_limits
    return threadpool_limits(threads)


def residual_norm_ld(A, b, x):
    """||b - A x|| evaluated in 80-bit long double, so tiny residuals are not swamped by
    the rounding error (~u ||b||) of a double-precision evaluation."""
    LD = np.longdouble
    return float(np.linalg.norm(b.astype(LD) - A.astype(LD) @ np.asarray(x).astype(LD)))


def rs_exact(A, x, x_star, r_star_norm):
    """Residual suboptimality (||r(x)|| - ||r*||)/||r*|| without cancellation, using
    ||r(x)||^2 = ||r*||^2 + ||A(x - x*)||^2  (r* is orthogonal to range(A)):
        RS = t^2 / (1 + sqrt(1 + t^2)),   t = ||A(x - x*)|| / ||r*||.   Always >= 0."""
    t = np.linalg.norm(A @ (x - x_star)) / r_star_norm
    return t * t / (1.0 + np.sqrt(1.0 + t * t))


def accuracy(m=4000, n=50, conds=(1e3, 1e10), resids=(1e-10, 1e-3), seed=0, n_sketch_seeds=5):
    """
    Accuracy against the EXACT solution of the stored problem (exact_reference).
      FE/scale : forward error / [u (kappa + kappa^2 ||r||)] -- O(1) means as accurate as a
                 backward stable solver can be; >> 1 means the method lost accuracy.
      RS       : (||r(x)|| - ||r*||) / ||r*||, via rs_exact (no cancellation).
      BE       : Karlson-Walden backward error / ||A||_F (validated against the exact formula).
    Randomized methods are run with n_sketch_seeds different sketches; median [max] shown.
    """
    print(f"\nACCURACY  m={m}, n={n}  -- median [max] over {n_sketch_seeds} sketch seeds")
    for cond in conds:
        for resid in resids:
            A, b, _, _ = random_ls_problem(m, n, cond, resid, seed=seed)
            xe = exact_reference(A, b)
            rne = residual_norm_ld(A, b, xe)
            scale = fe_scale(cond, rne / (np.linalg.norm(A, 2) * np.linalg.norm(xe)))
            svd = np.linalg.svd(A, full_matrices=False)
            print(f"\n  cond={cond:.0e}  ||r*||={resid:.0e}   FE scale={scale:.1e}")
            print(f"  {'method':<14}{'FE/scale':>18}{'RS':>20}{'BE':>20}{'iters':>7}")
            for name, f in SOLVERS.items():
                seeds = [0] if name.startswith(("QR", "SVD")) else range(n_sketch_seeds)
                fe, rs, be, it = [], [], [], []
                for sd in seeds:
                    x, info = f(A, b, seed + 1000 * sd)
                    fe.append(rl.forward_error(x, xe) / scale)
                    rs.append(rs_exact(A, x, xe, rne))
                    be.append(rl.backward_error_kw(A, b, x, svd))
                    it.append(info.get("iters", 0))
                cell = lambda v: f"{np.median(v):8.1e} [{np.max(v):7.1e}]"
                print(f"  {name:<14}{cell(fe):>18}{cell(rs):>20}{cell(be):>20}{int(np.median(it)):7d}")


def rank_test(m=4000, n=50, k=40, seed=0):
    print(f"\nRANK-DEFICIENT  m={m}, n={n}, rank={k}  (x* = min-norm solution)")
    A, b, xt, _ = random_ls_problem(m, n, cond=1e6, resid=1e-4, rank=k, seed=seed)
    rn = residual_norm_ld(A, b, np.linalg.lstsq(A, b, rcond=None)[0])   # optimal residual of stored problem
    SOLVERS_R = dict(SOLVERS_ALL)
    SOLVERS_R["CQRRPT-LS paper-tol"] = lambda A, b, s: rl.cqrrpt_lstsq(A, b, seed=s, stage1_rtol="paper")
    for name in ("SVD (gelsd)", "QRCP (gelsy)", "CQRRPT-LS", "CQRRPT-LS paper-tol", "SPIR"):
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x, info = SOLVERS_R[name](A, b, seed)
            rs = (residual_norm_ld(A, b, x) - rn) / rn
            print(f"  {name:<20} residual subopt {rs:9.1e}   ||x||={np.linalg.norm(x):9.2e}"
                  f"   rank={info.get('rank', '-')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<20} FAILED: {type(e).__name__}: {e}")
    print("  (CQRRPT gives the *basic* solution: optimal residual, but larger ||x|| than min-norm.")
    print("   A negative value with a huge ||x|| means the method used the rounding-noise directions")
    print("   (sigma ~ u) as if they were real: it 'beats' the rank-40 optimum by fitting noise.)")


def timing(m=100_000, n=200, cond=1e8, resid=1e-4, reps=5, seed=0, threads=THREADS):
    """
    Wall-clock comparison.  Methodology: A is column-major (all methods get the same input);
    one warm-up call per method; then `reps` calls with different sketch seeds; report the
    median and the min.  Time includes any copies a method makes (every method leaves A intact).
    Forward error is against the exact reference solution of the stored problem.
    """
    A, b, _, _ = random_ls_problem(m, n, cond, resid, seed=seed)
    xe = reference(A, b, cond, resid)
    ctx = _limit_threads(threads)
    print(f"\nTIMING  m={m}, n={n}, cond={cond:.0e}  threads={threads or 'all'}  "
          f"median [min] of {reps}")
    try:
        print(f"  {'method':<14}{'time [s]':>18}{'FE':>10}   breakdown (median run)")
        for name, f in SOLVERS.items():
            f(A, b, seed)                                   # warm-up
            runs = []
            for r in range(reps):
                t0 = time.perf_counter()
                x, info = f(A, b, seed + 1 + r)
                runs.append((time.perf_counter() - t0, x, info))
            runs.sort(key=lambda z: z[0])
            tmed, x, info = runs[len(runs) // 2]
            br = {k: round(v, 3) for k, v in info["timings"].items() if k != "total"}
            print(f"  {name:<14}{tmed:9.3f} [{runs[0][0]:6.3f}]"
                  f"{rl.forward_error(x, xe):10.1e}   {br}")
    finally:
        if ctx is not None:
            ctx.unregister()
        rl.SKETCH_THREADS = None


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("accuracy", "all"):
        accuracy()
    if what in ("rank", "all"):
        rank_test()
    if what in ("timing", "all"):
        timing()
