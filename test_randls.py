"""
pytest suite for randls.py.  Run:  python -m pytest -q test_randls.py   (~30 s)

Each test checks a mathematical property stated in randomized_ls_algorithms.tex or in the
source papers, on small problems, against independent computations.
"""
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

import randls as rl
from experiments import exact_reference, fe_scale, random_ls_problem, rs_exact

U = rl.U_ROUND


@pytest.fixture(scope="module")
def easy():
    A, b, _, _ = random_ls_problem(3000, 40, cond=1e4, resid=1e-3, seed=11)
    return A, b, exact_reference(A, b)


@pytest.fixture(scope="module")
def hard():
    A, b, _, _ = random_ls_problem(3000, 40, cond=1e10, resid=1e-3, seed=12)
    return A, b, exact_reference(A, b)


def exact_backward_error(A, b, x):
    """Walden-Karlson-Sun exact backward error (perturb A only) / ||A||_F."""
    r = b - A @ x
    phi = np.linalg.norm(r) / np.linalg.norm(x)
    P = np.eye(len(b)) - np.outer(r, r) / (r @ r)
    smin = np.linalg.svd(np.hstack([A, phi * P]), compute_uv=False)[-1]
    return min(phi, smin) / np.linalg.norm(A)


# ---------------------------------------------------------------- sketch
@pytest.mark.parametrize("zeta", [1, 4, 8])
def test_sparse_sign_structure(zeta):
    d, m = 120, 5000
    S = rl.sparse_sign(d, m, zeta, seed=0).tocsc()
    assert S.shape == (d, m)
    assert np.all(np.diff(S.indptr) == zeta)                       # zeta nonzeros per column
    for j in range(0, m, 97):                                      # distinct rows per column
        rows = S.indices[S.indptr[j]:S.indptr[j + 1]]
        assert len(np.unique(rows)) == zeta
    assert np.allclose(np.abs(S.data), 1 / np.sqrt(zeta))
    assert np.allclose(sp.linalg.norm(S, axis=0), 1.0)              # unit-norm columns
    assert (abs(S - rl.sparse_sign(d, m, zeta, seed=0)) > 0).nnz == 0   # reproducible


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("threads", [1, 2])
def test_apply_sketch_matches_scipy(order, threads):
    rng = np.random.default_rng(1)
    A = np.asarray(rng.standard_normal((20000, 30)), order=order)
    S = rl.sparse_sign(200, 20000, 8, seed=2)
    rl.SKETCH_THREADS = threads
    try:
        np.testing.assert_allclose(rl._apply_sketch(S, A), S @ A, rtol=1e-12, atol=1e-12)
    finally:
        rl.SKETCH_THREADS = None
    As = sp.random(20000, 30, density=0.01, random_state=3, format="csr")
    np.testing.assert_allclose(rl._apply_sketch(S, As), (S @ As).toarray(), atol=1e-14)


def test_sketch_embedding_distortion_matches_theory():
    """Sparse sign sketch on an incoherent orthonormal basis: distortion ~ sqrt(n/d)."""
    m, n, d = 20000, 50, 600
    Q = np.linalg.qr(np.random.default_rng(4).standard_normal((m, n)))[0]
    s = np.linalg.svd(rl.sparse_sign(d, m, 8, seed=5) @ Q, compute_uv=False)
    eta = max(1 - s[-1], s[0] - 1)
    assert 0.6 * np.sqrt(n / d) < eta < 1.4 * np.sqrt(n / d)


def test_sketch_and_factor_is_sketched_lstsq(easy):
    A, b, _ = easy
    out = rl.sketch_and_factor(A, b, 200, 8, seed=6)
    S = out["S"]
    SA, Sb = S @ A, S @ b
    x_direct = np.linalg.lstsq(SA, Sb, rcond=None)[0]
    np.testing.assert_allclose(out["x0"], x_direct, rtol=1e-8)
    assert np.isclose(out["rho"], np.linalg.norm(Sb - SA @ out["x0"]), rtol=1e-8)
    np.testing.assert_allclose(out["R"].T @ out["R"], SA.T @ SA, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------- metrics / ground truth
def test_exact_reference_against_rationals():
    A, b, _, _ = random_ls_problem(25, 3, cond=1e5, resid=1e-2, seed=7)
    F = [[Fraction(v) for v in row] for row in A]
    fb = [Fraction(v) for v in b]
    G = [[sum(F[i][j] * F[i][k] for i in range(25)) for k in range(3)] for j in range(3)]
    c = [sum(F[i][j] * fb[i] for i in range(25)) for j in range(3)]
    M = [G[i] + [c[i]] for i in range(3)]
    for p in range(3):
        for i in range(p + 1, 3):
            f = M[i][p] / M[p][p]
            M[i] = [a - f * q for a, q in zip(M[i], M[p])]
    x = [Fraction(0)] * 3
    for i in reversed(range(3)):
        x[i] = (M[i][3] - sum(M[i][j] * x[j] for j in range(i + 1, 3))) / M[i][i]
    np.testing.assert_allclose(exact_reference(A, b), [float(v) for v in x], rtol=1e-15)


def test_kw_estimate_close_to_exact_backward_error():
    A, b, xt, _ = random_ls_problem(200, 10, cond=1e6, resid=1e-3, seed=8)
    svd = np.linalg.svd(A, full_matrices=False)
    rng = np.random.default_rng(9)
    for x in (rl.qr_lstsq(A, b)[0], xt + 1e-9 * rng.standard_normal(10), rl.sas(A, b, seed=1)[0]):
        ratio = rl.backward_error_kw(A, b, x, svd) / exact_backward_error(A, b, x)
        assert 0.5 < ratio < 1.5


def test_rs_exact_nonnegative_and_correct(easy):
    A, b, xe = easy
    rn = np.linalg.norm(b - A @ xe)
    x = xe + 1e-3 * np.ones_like(xe)
    direct = (np.linalg.norm(b - A @ x) - rn) / rn
    assert rs_exact(A, x, xe, rn) >= 0
    assert np.isclose(rs_exact(A, x, xe, rn), direct, rtol=1e-6)


# ---------------------------------------------------------------- solvers: accuracy
@pytest.mark.parametrize("solver", [rl.spir, rl.iterative_sketch, rl.cqrrpt_lstsq, rl.qr_lstsq])
def test_accurate_solvers_easy(easy, solver):
    A, b, xe = easy
    x = (solver(A, b) if solver is rl.qr_lstsq else solver(A, b, seed=3))[0]
    assert rl.forward_error(x, xe) < 100 * fe_scale(1e4, 1e-3)


def test_sas_residual_inflation_matches_gaussian_theory(easy):
    A, b, xe = easy
    rn = np.linalg.norm(b - A @ xe)
    n, d = A.shape[1], 160
    theory = np.sqrt(1 + n / (d - n - 1)) - 1
    rs = [rs_exact(A, rl.sas(A, b, gamma=d / n, seed=s)[0], xe, rn) for s in range(30)]
    assert 0.6 * theory < np.mean(rs) < 1.5 * theory


def test_forward_stability_on_hard_problem(hard):
    A, b, xe = hard
    scale = fe_scale(1e10, 1e-3)
    for f in (rl.spir, rl.iterative_sketch, rl.cqrrpt_lstsq):
        assert rl.forward_error(f(A, b, seed=4)[0], xe) < 10 * scale


def test_backward_stability_spir_vs_momentum(hard):
    """Paper claims: SPIR backward stable; iterative sketching (momentum) is not."""
    A, b, _ = hard
    svd = np.linalg.svd(A, full_matrices=False)
    be_spir = rl.backward_error_kw(A, b, rl.spir(A, b, seed=5)[0], svd)
    be_qr = rl.backward_error_kw(A, b, rl.qr_lstsq(A, b)[0], svd)
    be_mom = rl.backward_error_kw(A, b, rl.iterative_sketch(A, b, seed=5)[0], svd)
    assert be_spir < 10 * U and be_qr < 10 * U
    assert be_mom > 100 * be_spir


def test_momentum_parameters_are_polyak_optimal():
    n, d = 50, 600
    eta = np.sqrt(n / d)
    L, mu = (1 - eta) ** -2, (1 + eta) ** -2
    alpha = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    beta = ((np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))) ** 2
    A, b, _, _ = random_ls_problem(2000, n, 1e3, 1e-3, seed=10)
    _, info = rl.iterative_sketch(A, b, gamma=d / n, seed=1, iters=1)
    assert np.isclose(info["alpha"], alpha) and np.isclose(info["beta"], beta)


def test_momentum_convergence_rate_is_eta():
    A, b, _, _ = random_ls_problem(8000, 50, 1e5, 1e-6, seed=13)
    xe = exact_reference(A, b)
    _, info = rl.iterative_sketch(A, b, gamma=4, seed=2, iters=30, return_history=True, x_true=xe)
    h = np.array(info["history"])
    rate = (h[20] / h[5]) ** (1 / 15)
    assert 0.35 < rate < 0.65            # eta = sqrt(1/4) = 0.5


def test_spir_stopping_rule_loses_nothing(hard):
    A, b, xe = hard
    x1, _ = rl.spir(A, b, seed=6)
    x2, _ = rl.spir(A, b, seed=6, rtol=0.0, maxit=60)
    scale = fe_scale(1e10, 1e-3)
    assert abs(rl.forward_error(x1, xe) - rl.forward_error(x2, xe)) < scale


# ---------------------------------------------------------------- CQRRPT
def test_cqrrpt_factorization(hard):
    A, _, _ = hard
    Q, R, J, info = rl.cqrrpt(A, seed=7)
    k = info["rank"]
    assert sorted(J) == list(range(A.shape[1]))
    assert np.allclose(R, np.triu(R))
    assert np.linalg.norm(Q.T @ Q - np.eye(k)) < 1e-13                 # orthogonality O(u)
    assert np.linalg.norm(A[:, J] - Q @ R) < 1e-14 * np.linalg.norm(A)  # reconstruction O(u)


def test_cqrrpt_formq_paths_agree(easy):
    A, b, _ = easy
    x1, _ = rl.cqrrpt_lstsq(A, b, seed=8, form_q=False)
    x2, _ = rl.cqrrpt_lstsq(A, b, seed=8, form_q=True)
    assert rl.forward_error(x1, x2) < 1e-10


def test_cqrrpt_rank_deficient():
    A, b, _, _ = random_ls_problem(3000, 40, cond=1e6, resid=1e-4, rank=30, seed=14)
    x, info = rl.cqrrpt_lstsq(A, b, seed=9)
    assert info["rank"] == 30
    x_svd = np.linalg.lstsq(A, b, rcond=None)[0]
    r_opt = np.linalg.norm(b - A @ x_svd)
    assert (np.linalg.norm(b - A @ x) - r_opt) / r_opt < 1e-8          # optimal residual


# ---------------------------------------------------------------- inputs
def test_sparse_input():
    As = (sp.random(20000, 30, density=0.05, random_state=0, format="csr")
          + sp.vstack([sp.eye(30), sp.csr_matrix((19970, 30))]))
    b = np.random.default_rng(0).standard_normal(20000)
    xr = np.linalg.lstsq(As.toarray(), b, rcond=None)[0]
    for f in (rl.iterative_sketch, rl.spir, rl.cqrrpt_lstsq):
        assert rl.forward_error(f(As, b, seed=0)[0], xr) < 1e-10


def test_rank_deficient_sketch_warns():
    A, b, _, _ = random_ls_problem(2000, 20, cond=1e6, resid=1e-4, rank=15, seed=15)
    with pytest.warns(RuntimeWarning):
        rl.sas(A, b, seed=0)
