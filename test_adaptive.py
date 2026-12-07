"""
pytest suite for adaptive.py and the multi-RHS / sparse additions to randls.py.
Run:  python -m pytest -q test_adaptive.py      (first run also calibrates the cost model, ~5 s)

Branch tests force the cost-model outcome with monkeypatch where the branch is about the
flowchart logic rather than about this machine's speeds, so they do not depend on hardware.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import adaptive as ad
import randls as rl
from benchmarks import dense_multi_rhs, sparse_ls_problem
from experiments import random_ls_problem


def path_has(info, s):
    return any(s in p for p in info["path"])


# ------------------------------------------------------------------ multi-RHS in randls
@pytest.fixture(scope="module")
def multi():
    A, B = dense_multi_rhs(6000, 40, 1e6, 1e-4, 6, seed=3)
    return A, B, np.linalg.lstsq(A, B, rcond=None)[0]


@pytest.mark.parametrize("solver", [
    lambda A, B: rl.qr_lstsq(A, B),
    lambda A, B: rl.spir(A, B, seed=0),
    lambda A, B: rl.iterative_sketch(A, B, seed=0),
    lambda A, B: rl.cqrrpt_lstsq(A, B, seed=0),
    lambda A, B: rl.sas(A, B, seed=0),
])
def test_block_solve_equals_column_solves(multi, solver):
    """One call with B (m x k) == k calls with its columns (same sketch seed)."""
    A, B, _ = multi
    X, _ = solver(A, B)
    assert X.shape == (A.shape[1], B.shape[1])
    Xc = np.column_stack([solver(A, B[:, j])[0] for j in range(B.shape[1])])
    np.testing.assert_allclose(X, Xc, rtol=0, atol=1e-8 * np.abs(Xc).max())


@pytest.mark.parametrize("solver", [
    lambda A, B: rl.spir(A, B, seed=0), lambda A, B: rl.cqrrpt_lstsq(A, B, seed=0),
    lambda A, B: rl.iterative_sketch(A, B, seed=0)])
def test_block_solve_accurate(multi, solver):
    A, B, Xr = multi
    X, _ = solver(A, B)
    assert np.linalg.norm(X - Xr) / np.linalg.norm(Xr) < 1e-7      # FE scale here ~1e-8


def test_block_cg_freezes_converged_columns():
    """A zero right-hand side column converges at step 0 and must stay exactly zero."""
    A, b, _, _ = random_ls_problem(4000, 30, 1e4, 1e-3, seed=1)
    B = np.column_stack([b, np.zeros_like(b), 2 * b])
    X, info = rl.spir(A, B, seed=0)
    assert np.all(X[:, 1] == 0)
    np.testing.assert_allclose(X[:, 2], 2 * X[:, 0], rtol=1e-10)


# ------------------------------------------------------------------ threaded sparse kernels
@pytest.mark.parametrize("X_shape,order", [((200,), "C"), ((200, 7), "C"), ((200, 7), "F")])
def test_row_blocked_csr_matches_scipy(X_shape, order):
    A = sp.random(300_000, 200, density=0.01, random_state=1, format="csr")
    op = rl.RowBlockedCSR(A, workers=4)
    X = np.asarray(np.random.default_rng(0).standard_normal(X_shape), order=order)
    np.testing.assert_allclose(op.matvec(X), A @ X, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rl._matvec(op, X), A @ X, rtol=1e-13, atol=1e-13)   # reused buffer
    R = A @ X
    np.testing.assert_allclose(op.rmatvec(R), A.T @ R, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(op @ X, A @ X, rtol=1e-13, atol=1e-13)


def test_threaded_sparse_sketch_matches_scipy():
    A = sp.random(100_000, 300, density=0.02, random_state=2, format="csr")
    S = rl.sparse_sign(900, 100_000, 8, seed=1)
    np.testing.assert_allclose(rl._apply_sketch(S, A), (S @ A).toarray(), atol=1e-12)


def test_sparse_solvers_accurate():
    A, b = sparse_ls_problem(30_000, 120, 0.02, cond=1e5, seed=4)
    xr = np.linalg.lstsq(A.toarray(), b, rcond=None)[0]
    for f in (lambda: rl.spir(A, b, gamma=3, seed=0), lambda: rl.cqrrpt_lstsq(A, b, seed=0)):
        x, _ = f()
        assert np.linalg.norm(x - xr) / np.linalg.norm(xr) < 1e-9


# ------------------------------------------------------------------ cost model & certificate
def test_spir_iteration_model():
    """The model counts CG steps down to u (CG contracting at ~1/sqrt(gamma)): close for a
    large residual, an upper estimate when a small residual lets SPIR stop on its floor."""
    rng = np.random.default_rng(2)
    A = rng.standard_normal((20_000, 100))
    for b, lo in ((rng.standard_normal(20_000), 0.6), (A @ rng.standard_normal(100) + 1e-6, 0.3)):
        for g in (3, 12):
            _, info = rl.spir(A, b, gamma=g, seed=1)
            assert lo < info["iters"] / ad.spir_iterations(g) < 1.15


def test_cost_model_trends():
    P = ad.machine_profile()
    c1 = ad.predict_costs(200_000, 1000, 1, int(2e5 * 1000 * 0.002), True, P)
    c50 = ad.predict_costs(200_000, 1000, 50, int(2e5 * 1000 * 0.002), True, P)
    assert c1["SPIR"] < c1["CQRRPT-LS"] / 2            # very sparse: SPIR clearly cheaper
    assert c50["CQRRPT-LS"] < 1.2 * c1["CQRRPT-LS"]     # CQRRPT's cost is nearly flat in k,
    assert c50["SPIR"] - c1["SPIR"] > 1.5 * (c50["CQRRPT-LS"] - c1["CQRRPT-LS"])  # SPIR pays per RHS
    d = ad.predict_costs(100_000, 300, 1, 100_000 * 300, False, P)
    assert d["CQRRPT-LS"] < d["QR"]                     # dense: one sketch beats Householder


def test_certificate_separates_stable_from_unstable():
    A, b, x_true, _ = random_ls_problem(5000, 50, 1e8, 1e-2, seed=5)
    x = rl.qr_lstsq(A, b)[0]
    assert ad.certificate(A, b, x) < ad.CERT_TOL / 10
    assert ad.certificate(A, b, x + 1e-8 * np.linalg.norm(x)) > ad.CERT_TOL
    assert ad.certificate(A, b, rl.sas(A, b, seed=0)[0]) > ad.CERT_TOL
    assert ad.certificate(A, b, np.full(50, np.nan)) == np.inf


# ------------------------------------------------------------------ every flowchart branch
def run(A, B, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ad.adaptive_lstsq(A, B, seed=0, **kw)


def assert_stable(A, B, x):
    assert ad.certificate(A, B, x) <= ad.CERT_TOL


def test_N1_small_and_not_tall():
    A, b = dense_multi_rhs(800, 30, 1e6, 1e-4, 1)
    x, info = run(A, b)
    assert info["method"].startswith("QRCP") and path_has(info, "N1:")
    A, b = dense_multi_rhs(2000, 800, 1e4, 1e-4, 1)
    x, info = run(A, b)
    assert info["method"].startswith("QRCP") and path_has(info, "not tall")
    assert_stable(A, b, x)


def test_N2_min_norm():
    A, b = dense_multi_rhs(8000, 60, 1e6, 1e-4, 1, rank=40)
    x, info = run(A, b, min_norm=True)
    assert info["method"].startswith("SVD")
    np.testing.assert_allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-12, atol=1e-14)


def test_N3_low_accuracy_sas_meets_tol():
    A, b = dense_multi_rhs(40_000, 100, 1e8, 1e-1, 1)
    rstar = np.linalg.norm(b - A @ rl.qr_lstsq(A, b)[0])
    for tol in (0.1, 0.03):
        x, info = run(A, b, tol=tol)
        assert info["method"] == "SAS" and path_has(info, "N3: tol")
        assert np.linalg.norm(b - A @ x) <= (1 + tol) * rstar


def test_N3_tight_tol_falls_through():
    A, b = dense_multi_rhs(10_000, 100, 1e4, 1e-1, 1)          # (1 + 1/0.01) n > m / 4
    x, info = run(A, b, tol=0.01)
    assert info["method"] != "SAS" and path_has(info, "not << m")


def test_N4_dense_never_picks_momentum_or_sas():
    A, b = dense_multi_rhs(50_000, 200, 1e8, 1e-4, 1)
    x, info = run(A, b)
    assert info["method"] in ("CQRRPT-LS", "QR (dgels)", "SPIR")
    assert_stable(A, b, x)


def test_N4_memory_guard(monkeypatch):
    monkeypatch.setattr(ad, "MEM_FRACTION", 1e-12)
    A, b = dense_multi_rhs(20_000, 100, 1e6, 1e-4, 1)
    x, info = run(A, b)
    assert info["method"] == "SPIR" and path_has(info, "does not fit")
    assert_stable(A, b, x)


def _spir_cheapest(monkeypatch):
    monkeypatch.setattr(ad, "predict_costs", lambda *a, **k: {"SPIR": 1.0, "_spir_gamma": 3,
                                                               "CQRRPT-LS": 2.0, "QR": 3.0})


def test_N5_full_rank_goes_to_spir_reusing_probe(monkeypatch):
    _spir_cheapest(monkeypatch)
    A, B = sparse_ls_problem(30_000, 100, 0.02, cond=1e6, k=3, seed=1)
    X, info = run(A, B)
    assert info["method"] == "SPIR" and path_has(info, "sketch reused")
    assert info["solver_info"]["d"] == 300                    # gamma = 3 from the cost model
    assert_stable(A, B, X)


def test_N5_rank_deficient_goes_to_cqrrpt(monkeypatch):
    _spir_cheapest(monkeypatch)
    A, b = sparse_ls_problem(30_000, 100, 0.02, cond=1e4, dup_cols=7, seed=2)
    with pytest.warns(RuntimeWarning, match="rank = 93"):
        x, info = ad.adaptive_lstsq(A, b, seed=0)
    assert info["method"] == "CQRRPT-LS" and path_has(info, "rank deficient") and info["rank"] == 93
    assert_stable(A, b, x)


def test_N6_certificate_fallback(monkeypatch):
    """zeta = 1 on a coherent matrix: CQRRPT loses directions; the certificate must catch it."""
    monkeypatch.setattr(ad, "ZETA", 1)
    monkeypatch.setattr(ad, "predict_costs", lambda *a, **k: {"SPIR": 3.0, "_spir_gamma": 12,
                                                               "CQRRPT-LS": 1.0, "QR": 3.0})
    A, b = dense_multi_rhs(20_000, 100, 1e6, 1e-4, 1, coherent=True)
    with pytest.warns(RuntimeWarning, match="failed the certificate"):
        x, info = ad.adaptive_lstsq(A, b, seed=3)
    assert info["method"] == "QRCP (gelsy) [fallback]" and path_has(info, "fallback")
    assert_stable(A, b, x)


def test_real_cost_model_on_clear_cut_cases():
    """No monkeypatching: very sparse -> SPIR; dense -> a dense direct method (>= 5x margins)."""
    A, b = sparse_ls_problem(150_000, 600, 0.002, cond=1e6, seed=6)
    _, info = run(A, b)
    assert info["method"] == "SPIR"
    A, b = dense_multi_rhs(50_000, 300, 1e6, 1e-4, 20)
    _, info = run(A, b)
    assert info["method"] in ("CQRRPT-LS", "QR (dgels)")


@pytest.mark.parametrize("method", ["qr", "qrcp", "svd", "sas", "spir", "momentum", "cqrrpt"])
def test_forced_methods(method):
    A, b = dense_multi_rhs(5000, 40, 1e4, 1e-4, 1)
    x, info = run(A, b, method=method)
    assert x.shape == (40,) and path_has(info, "forced")


def test_input_validation():
    with pytest.raises(ValueError):
        ad.adaptive_lstsq(np.ones((10, 3)), np.ones(9))
    with pytest.raises(ValueError):
        ad.adaptive_lstsq(np.ones(10), np.ones(10))
