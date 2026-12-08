"""
meta.py -- the meta-algorithm of HYPOTHESIS-1.md, with every blank filled in.

    X, info = meta_lstsq(A, B, tol=None, stability="backward")

solves min_X ||B - A X||_F for a tall A (m x n, dense ndarray or scipy.sparse) and B of shape
(m,) or (m, k) by walking the flowchart of HYPOTHESIS-1-RESULTS.md:

    N1  tall and wide enough?            no  -> Leaf 1  Householder QR
    N2  rough residual acceptable?       yes -> Leaf 2  sketch-and-solve          (returns, no N6)
    S0  one sparse-sign sketch: R, kappa_hat = cond(R), warm start X0, r_hat = ||B - A X0||/||B||
    N3  kappa_hat * u large?             yes -> Leaf 3  CQRRPT-LS
    N4  dense, or many right-hand sides? yes -> Leaf 4
    N5  backward stability / hard?       yes -> Leaf 5  SPIR on the Step-0 sketch
                                         no  -> Leaf 6
    N6  certificate rho <= c * u ?       no  -> fallback

Only the five solvers of randls.py are used (qr_lstsq, sketch_and_factor = SAS, spir,
iterative_sketch, cqrrpt_lstsq).  Every number in THRESHOLDS and every leaf's solver was
measured by flowchart_discovery.py (results/flowchart_discovery/summary.txt, thresholds.json);
the comment next to each entry names the experiment it comes from.  The timing-driven entries
(N1, N2, N4) belong to the machine and thread count of that run; the accuracy-driven ones
(S0, N3, N5, N6) do not.  Pass `thresholds={...}` to override any of them.

This module is independent of adaptive.py (the earlier cost-model dispatcher).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import scipy.sparse as sp

import randls as rl

U = rl.U_ROUND

# Solver names used in THRESHOLDS["L4_solver"], ["L6_solver"], ["fallback"]
QR, SAS, SPIR, ISM, CQRRPT = "QR", "SAS", "SPIR", "IS-Momentum", "CQRRPT-LS"

# Measured values: full sweep of flowchart_discovery.py on an Apple M4 Max, 14 threads
# (results/flowchart_discovery_m4/thresholds.json, "Run 1").  A timing-only repeat
# (results/flowchart_discovery_m4_rep2, "Run 2") moved N1 to m/n >= 10 and n >= 80 and
# N4_density_k to 1; load it with load_thresholds() to compare.
THRESHOLDS = dict(
    # --- N1 [shape & width]: randomized route iff m/n >= N1_aspect and n >= N1_width   (Exp. 1)
    N1_aspect=50.0,
    N1_width=50,
    # --- N2 [tolerance]: SAS iff tol >= N2_tol and (1 + 1/tol) n <= m / N2_ratio       (Exp. 2)
    N2_tol=0.01,
    N2_ratio=9.8,
    L2_zeta=4,               # smallest zeta at which SAS met its residual bound on coherent A (Exp. 3a)
    # --- S0 [shared sketch]                                                             (Exp. 3)
    S0_zeta=4,
    S0_gamma=12.0,           # d = S0_gamma * n; SPIR in Leaf 5 / 6 runs on this sketch (Exp. 5)
    # --- N3 [rank]: CQRRPT-LS iff kappa_hat * u >= N3                                   (Exp. 4)
    N3=0.0411,
    L3_zeta=4,
    L3_gamma=1.25,
    # --- N4 [density & #RHS]: Leaf 4 iff density >= N4_density or density * k >= N4_density_k (Exp. 5)
    N4_density=1.0,
    N4_density_k=0.5,
    L4_solver=CQRRPT,
    # --- N5 [stability + hardness]: Leaf 5 iff backward mode or kappa_hat * r_hat >= N5  (Exp. 6)
    N5=1.53e7,
    L6_solver=SPIR,          # Exp. 6: IS-Momentum was fastest in 0/96 cells, so Leaf 6 = SPIR
    L6_gamma=20.0,           # only used if L6_solver is IS-Momentum (it then draws its own sketch)
    # --- N6 [certificate]: pass iff rho <= N6 * u                                       (Exp. 7)
    N6=64.9,
    fallback=QR,
)


def load_thresholds(path):
    """THRESHOLDS overrides from a flowchart_discovery.py thresholds.json.

    A full sweep sets every node.  A partial run (no Exp. 4, so no "N3" entry, such as the
    timing-only repeat of Exps. 1, 2, 5) sets only the timing-driven nodes N1, N2, N4: its
    N6 would be fitted on a fraction of the runs.  Returns a dict for meta_lstsq(thresholds=...)."""
    import json
    with open(path) as f:
        J = json.load(f)
    T = {}
    if "N1" in J:
        T.update(N1_aspect=float(J["N1"]["m_over_n"]), N1_width=float(J["N1"]["n"]))
    if "N2" in J:
        T.update(N2_tol=float(J["N2"]["tol"]), N2_ratio=float(J["N2"]["ratio"]))
    if "N4" in J:
        T.update(N4_density=float(J["N4"]["density"]), N4_density_k=float(J["N4"]["dk"]))
    if "N3" in J:                                     # full sweep: accuracy-driven nodes too
        T["N3"] = float(J["N3"]["kappa_hat_u"])
        if J.get("S0", {}).get("zeta"):
            T["S0_zeta"] = T["L3_zeta"] = int(J["S0"]["zeta"])
        if J.get("N2", {}).get("zeta"):
            T["L2_zeta"] = int(J["N2"]["zeta"])
        if "L5_gamma" in J:
            T["S0_gamma"] = float(J["L5_gamma"])
        if "N5" in J:
            T["N5"] = float(J["N5"]["cutoff"])
        if "N6" in J:
            T["N6"] = float(J["N6"]["cutoff"])
    return T


def _fro(A):
    return float(sp.linalg.norm(A)) if sp.issparse(A) else float(np.linalg.norm(A))


def density(A):
    """Stored density of A: nnz / (m n) for scipy.sparse input, 1 for an ndarray."""
    return A.nnz / (A.shape[0] * A.shape[1]) if sp.issparse(A) else 1.0


def certificate(A, B, X, normA=None):
    """
    N6: rho = ||A^T r|| / (||A||_F (||A||_F ||x|| + ||r||)), r = b - A x, maximised over the
    right-hand sides.  Costs one product with A and one with A^T.  rho ~ u for a backward
    stable solution of a full-rank problem.  It does not see rank deficiency (a blown-up x
    can have a tiny rho), which is why N3 runs first.
    """
    normA = _fro(A) if normA is None else normA
    X2, B2 = np.reshape(X, (A.shape[1], -1)), np.reshape(B, (A.shape[0], -1))
    if not np.all(np.isfinite(X2)):
        return np.inf
    with np.errstate(all="ignore"):
        R = B2 - A @ X2
        g = np.linalg.norm(A.T @ R, axis=0)
        den = normA * (normA * np.linalg.norm(X2, axis=0) + np.linalg.norm(R, axis=0))
        rho = np.where(den > 0, g / np.where(den > 0, den, 1.0), 0.0)
    rho = float(np.max(rho))
    return rho if np.isfinite(rho) else np.inf


def _solve(name, A, B, T, rng, sketch=None):
    """Run one of the five solvers with the parameters of THRESHOLDS.  Returns (X, sub_info)."""
    if name == QR:
        return rl.qr_lstsq(A, B)
    if name == CQRRPT:
        return rl.cqrrpt_lstsq(A, B, gamma=T["L3_gamma"], zeta=T["L3_zeta"], rng=rng)
    if name == SPIR:
        if sketch is not None:
            return rl.spir(A, B, sketch=sketch)
        return rl.spir(A, B, gamma=T["S0_gamma"], zeta=T["S0_zeta"], rng=rng)
    if name == ISM:
        return rl.iterative_sketch(A, B, gamma=T["L6_gamma"], zeta=T["S0_zeta"], rng=rng)
    raise ValueError(f"unknown solver {name!r}")


def meta_lstsq(A, B, tol=None, stability="backward", seed=None, rng=None, thresholds=None):
    """
    Least squares by the filled-in flowchart.

    A          (m, n) ndarray or scipy.sparse matrix, m >= n.
    B          (m,) or (m, k).
    tol        None (default): solve to machine precision.  A float asks only for a residual
               within a factor 1 + tol of optimal, ||B - A X|| <= (1 + tol) ||R*||, which lets
               N2 choose sketch-and-solve.
    stability  "backward" (default) or "forward": what N5 has to guarantee.
    seed, rng  randomness of the sketches.
    thresholds dict overriding entries of THRESHOLDS.

    Returns X (same trailing shape as B) and info:
        leaf        "L1" ... "L6"
        solver      the solver whose X is returned
        path        one line per node visited, with the numbers that decided it
        kappa_hat, r_hat, density   the Step-0 diagnostics (None if not computed)
        rho_over_u  the N6 certificate of the returned X (None for Leaf 2)
        certified   rho <= N6 * u (None for Leaf 2)
        fallback    True if N6 failed and the fallback solver was run
        timings     step0, solve, certificate, fallback, total (seconds)
        solver_info the info dict of the underlying randls solver
    """
    if stability not in ("backward", "forward"):
        raise ValueError("stability must be 'backward' or 'forward'")
    if tol is not None and not tol > 0:
        raise ValueError("tol must be positive (or None for machine precision)")
    T = dict(THRESHOLDS)
    if thresholds:
        unknown = set(thresholds) - set(T)
        if unknown:
            raise KeyError(f"unknown threshold(s): {sorted(unknown)}")
        T.update(thresholds)
    m, n = A.shape
    if m < n:
        raise ValueError(f"meta_lstsq needs m >= n, got {m} x {n}")
    if B.shape[0] != m:
        raise ValueError("A and B have different numbers of rows")
    k = 1 if np.ndim(B) == 1 else B.shape[1]
    rng = rl._rng(rng, seed)
    path, tm = [], dict(step0=0.0, solve=0.0, certificate=0.0, fallback=0.0)
    info = dict(method="meta", leaf=None, solver=None, path=path, kappa_hat=None, r_hat=None,
                density=None, rho_over_u=None, certified=None, fallback=False, timings=tm,
                solver_info=None)
    t_start = time.perf_counter()

    def finish(X):
        tm["total"] = time.perf_counter() - t_start
        return X, info

    sketch, leaf, solver = None, None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # singular-sketch warnings: N3 handles them

        # ---------------------------------------------------------------- N1
        tall = m / n >= T["N1_aspect"] and n >= T["N1_width"]
        path.append(f"N1: m/n = {m / n:.3g} >= {T['N1_aspect']:g} and n = {n} >= {T['N1_width']:g}"
                    f" -> {'yes' if tall else 'no'}")
        if not tall:
            leaf, solver = "L1", QR
        else:
            # ------------------------------------------------------------ N2
            if tol is not None:
                d2 = int(np.ceil((1 + 1 / tol) * n))
                rough = tol >= T["N2_tol"] and d2 <= m / T["N2_ratio"]
                path.append(f"N2: tol = {tol:g} >= {T['N2_tol']:g} and (1 + 1/tol) n = {d2}"
                            f" <= m / {T['N2_ratio']:g} = {m / T['N2_ratio']:.0f} -> {'yes' if rough else 'no'}")
                if rough:
                    t0 = time.perf_counter()
                    out = rl.sketch_and_factor(A, B, max(d2, n + 1), T["L2_zeta"], rng=rng, warn=False)
                    tm["solve"] = time.perf_counter() - t0
                    info.update(leaf="L2", solver=SAS,
                                solver_info=dict(method="SAS", d=max(d2, n + 1), zeta=T["L2_zeta"]))
                    path.append(f"L2: SAS, d = {max(d2, n + 1)}, zeta = {T['L2_zeta']} (no certificate)")
                    return finish(out["x0"])
            else:
                path.append("N2: tol = None (machine precision) -> no")

            # ------------------------------------------------------------ S0
            t0 = time.perf_counter()
            d0 = int(np.ceil(T["S0_gamma"] * n))
            try:
                sketch = rl.sketch_and_factor(A, B, d0, T["S0_zeta"], rng=rng, warn=False)
            except np.linalg.LinAlgError:
                # R exactly singular (e.g. an all-zero column of A): the warm-start solve fails.
                # That is rank deficiency by definition, so N3 must route to CQRRPT-LS.
                sketch = None
            with np.errstate(all="ignore"):
                try:
                    kh = np.inf if sketch is None else float(np.linalg.cond(sketch["R"]))
                except np.linalg.LinAlgError:
                    kh = np.inf
            kh = kh if np.isfinite(kh) else np.inf
            dens = density(A)
            info.update(kappa_hat=kh, density=dens)
            tm["step0"] = time.perf_counter() - t0
            path.append(f"S0: sparse-sign sketch d = {d0}, zeta = {T['S0_zeta']}; kappa_hat = {kh:.3g}")

            # ------------------------------------------------------------ N3
            deficient = kh * U >= T["N3"]
            path.append(f"N3: kappa_hat * u = {kh * U:.3g} >= {T['N3']:g} -> {'yes' if deficient else 'no'}")
            if deficient:
                leaf, solver = "L3", CQRRPT
            else:
                # -------------------------------------------------------- N4
                blas3 = dens >= T["N4_density"] or dens * k >= T["N4_density_k"]
                path.append(f"N4: density = {dens:.3g} >= {T['N4_density']:g} or density * k = {dens * k:.3g}"
                            f" >= {T['N4_density_k']:g} -> {'yes' if blas3 else 'no'}")
                if blas3:
                    leaf, solver = "L4", T["L4_solver"]
                # -------------------------------------------------------- N5
                elif stability == "backward":
                    path.append("N5: backward stability requested -> yes")
                    leaf, solver = "L5", SPIR
                else:
                    t0 = time.perf_counter()
                    with np.errstate(all="ignore"):
                        rh = float(np.linalg.norm(B - A @ sketch["x0"]) / np.linalg.norm(B))
                    rh = rh if np.isfinite(rh) else np.inf
                    tm["step0"] += time.perf_counter() - t0
                    info["r_hat"] = rh
                    hard = kh * rh >= T["N5"]
                    path.append(f"N5: kappa_hat * r_hat/||B|| = {kh * rh:.3g} >= {T['N5']:g} -> {'yes' if hard else 'no'}")
                    leaf, solver = ("L5", SPIR) if hard else ("L6", T["L6_solver"])

        # -------------------------------------------------------------- leaf
        t0 = time.perf_counter()
        try:
            X, sub = _solve(solver, A, B, T, rng, sketch=sketch)
        except np.linalg.LinAlgError as err:                   # treated like a failed certificate
            X, sub = None, dict(error=str(err))
        tm["solve"] = time.perf_counter() - t0
        info.update(leaf=leaf, solver=solver, solver_info=sub)
        path.append(f"{leaf}: {solver}")

        # ---------------------------------------------------------------- N6
        t0 = time.perf_counter()
        normA = _fro(A)
        rho = np.inf if X is None else certificate(A, B, X, normA)
        tm["certificate"] = time.perf_counter() - t0
        ok = rho <= T["N6"] * U
        info.update(rho_over_u=rho / U, certified=bool(ok))
        path.append(f"N6: rho = {rho / U:.3g} u <= {T['N6']:g} u -> {'pass' if ok else 'fail'}")
        if not ok:
            fb = T["fallback"]
            if solver == fb and X is not None:
                path.append(f"fallback: {fb} is the solver that just ran; returning it uncertified")
            else:
                t0 = time.perf_counter()
                Xf, subf = _solve(fb, A, B, T, rng)
                rho_f = certificate(A, B, Xf, normA)
                tm["fallback"] = time.perf_counter() - t0
                info.update(fallback=True, solver=fb, solver_info=subf, leaf_rho_over_u=rho / U,
                            rho_over_u=rho_f / U, certified=bool(rho_f <= T["N6"] * U))
                path.append(f"fallback: {fb}, rho = {rho_f / U:.3g} u")
                X = Xf
    return finish(X)


def describe(thresholds=None):
    """The filled-in decision rules as text (handy in a REPL or a report)."""
    T = dict(THRESHOLDS, **(thresholds or {}))
    return "\n".join([
        f"N1  m/n >= {T['N1_aspect']:g} and n >= {T['N1_width']:g}          else Leaf 1: {QR}",
        f"N2  tol >= {T['N2_tol']:g} and (1 + 1/tol) n <= m/{T['N2_ratio']:g}    then Leaf 2: {SAS}"
        f" (d = ceil((1 + 1/tol) n), zeta = {T['L2_zeta']})",
        f"S0  sparse-sign sketch, zeta = {T['S0_zeta']}, d = {T['S0_gamma']:g} n",
        f"N3  kappa_hat * u >= {T['N3']:g}                 then Leaf 3: {CQRRPT}"
        f" (gamma = {T['L3_gamma']:g}, zeta = {T['L3_zeta']})",
        f"N4  density >= {T['N4_density']:g} or density * k >= {T['N4_density_k']:g}   then Leaf 4: {T['L4_solver']}",
        f"N5  backward mode or kappa_hat * r_hat/||B|| >= {T['N5']:g}   then Leaf 5: {SPIR}"
        f" (d = {T['S0_gamma']:g} n, zeta = {T['S0_zeta']});  else Leaf 6: {T['L6_solver']}",
        f"N6  rho <= {T['N6']:g} u                          else fallback: {T['fallback']}",
    ])
