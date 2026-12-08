"""
pytest suite for meta.py (the filled-in flowchart of HYPOTHESIS-1-RESULTS.md) and for the
measuring instruments of flowchart_discovery.py.
Run:  python -m pytest -q test_meta.py

The branch tests use small matrices.  Where a branch is reached only by large problems under
the measured thresholds (N1 sends everything small to Householder QR), the test lowers the
N1 thresholds with `thresholds=SMALL`; every other threshold stays at its measured value.
test_default_routing checks the unmodified thresholds on full-size shapes.
"""
import numpy as np
import pytest
import scipy.sparse as sp

import flowchart_discovery as fd
import meta
import randls as rl
from experiments import exact_reference

U = rl.U_ROUND
SMALL = dict(N1_aspect=10.0, N1_width=20)


def problem(m, n, cond, rho, k=1, density=1.0, rank=None, seed=0):
    """(A, B, oracle, reference) from the generators of the discovery script."""
    A = (fd.dense_matrix(m, n, cond, rank=rank, seed=seed) if density >= 1
         else fd.sparse_matrix(m, n, density, cond, rank=rank, seed=seed))
    orc = fd.Oracle(A)
    B, Xp = fd.make_rhs(orc, rho, k, seed=seed + 1)
    return A, B, orc, fd.Ref(orc, B, Xp)


def metrics(orc, B, X, ref):
    return fd.evaluate(orc, B, np.reshape(X, (orc.A.shape[1], -1)), ref)


def path_has(info, s):
    return any(s in p for p in info["path"])


# ------------------------------------------------------------- the reference solution
@pytest.mark.parametrize("cond,rho", [(1e3, 1e-3), (1e8, 1e-6), (1e10, 0.5)])
def test_dd_reference_matches_exact_rational_solve(cond, rho):
    """Oracle.dd_refine (double-double Bjorck refinement) agrees with the exact-integer
    normal-equations solve of experiments.exact_reference to a few u."""
    A, B, orc, ref = problem(400, 12, cond, rho, seed=5)
    assert ref.kind == "dd"
    x_exact = exact_reference(A, B[:, 0])
    assert np.linalg.norm(ref.x[0] - x_exact) <= 8 * U * np.linalg.norm(x_exact)


def test_dd_residual_has_double_double_accuracy():
    """b - A x with an error ~ u^2 * (|b| + |A||x|), checked against exact rational arithmetic
    on a residual that is pure rounding error (so plain double arithmetic has no correct digit)."""
    from fractions import Fraction as F
    rng = np.random.default_rng(0)
    A = rng.standard_normal((50, 7))
    x = rng.standard_normal(7)
    b = A @ x
    hi, lo = fd.dd_residual(A, b, x)
    for i in range(0, 50, 7):
        terms = [F(float(a)) * F(float(v)) for a, v in zip(A[i], x)]
        exact = F(float(b[i])) - sum(terms)
        scale = abs(F(float(b[i]))) + sum(abs(t) for t in terms)
        assert exact != 0
        assert abs(F(float(hi[i])) + F(float(lo[i])) - exact) <= scale * F(1, 2 ** 100)


def test_rhs_generator_hits_the_requested_residual():
    A, B, orc, ref = problem(2000, 30, 1e6, 1e-3, k=3, seed=2)
    assert ref.rstar_rel == pytest.approx(1e-3, rel=1e-6)


# ------------------------------------------------------------- N1 / Leaf 1
def test_leaf1_not_tall_goes_to_qr():
    A, B, orc, ref = problem(300, 40, 1e6, 1e-3, seed=1)
    X, info = meta.meta_lstsq(A, B)
    assert info["leaf"] == "L1" and info["solver"] == meta.QR
    assert info["certified"] and not info["fallback"]
    assert info["kappa_hat"] is None                      # no sketch was drawn
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_leaf1_too_skinny_goes_to_qr():
    A, B, orc, ref = problem(4000, 10, 1e3, 1e-3, seed=1)
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL)     # m/n = 400 but n = 10 < 20
    assert info["leaf"] == "L1" and info["solver"] == meta.QR


# ------------------------------------------------------------- N2 / Leaf 2
def test_leaf2_rough_tolerance_uses_sas_and_skips_the_certificate():
    A, B, orc, ref = problem(6000, 30, 1e4, 0.1, seed=3)
    X, info = meta.meta_lstsq(A, B, tol=0.5, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L2" and info["solver"] == meta.SAS
    assert info["certified"] is None and info["rho_over_u"] is None
    assert info["solver_info"]["d"] == 90                 # ceil((1 + 1/tol) n)
    assert metrics(orc, B, X, ref)["RS"] <= 0.5
    assert not path_has(info, "N6")


@pytest.mark.parametrize("tol", [1e-2, 1e-3])
def test_n2_rejects_tight_tolerances(tol):
    """tol below N2_tol, or a sketch (1 + 1/tol) n that is not much smaller than m."""
    A, B, orc, ref = problem(6000, 30, 1e4, 0.1, seed=3)
    X, info = meta.meta_lstsq(A, B, tol=tol, thresholds=SMALL, seed=0)
    assert info["leaf"] != "L2"
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13


# ------------------------------------------------------------- N3 / Leaf 3
@pytest.mark.parametrize("density", [1.0, 0.05])
def test_leaf3_rank_deficient_goes_to_cqrrpt(density):
    A, B, orc, ref = problem(4000, 40, 1e3, 1e-3, density=density, rank=30, seed=4)
    assert orc.rank == 30
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L3" and info["solver"] == meta.CQRRPT
    assert info["kappa_hat"] * U >= meta.THRESHOLDS["N3"]
    assert info["solver_info"]["rank"] == 30
    met = metrics(orc, B, X, ref)
    assert met["BE"] <= 1e-13 and met["xratio"] <= 1e3    # optimal residual, no blow-up
    assert not info["fallback"]


def test_n3_full_rank_ill_conditioned_stays_out_of_leaf3():
    A, B, orc, ref = problem(4000, 40, 1e10, 1e-6, seed=4)
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L4"
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13


# ------------------------------------------------------------- N4 / Leaf 4
def test_leaf4_dense():
    A, B, orc, ref = problem(4000, 40, 1e6, 1e-3, k=3, seed=6)
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L4" and info["solver"] == meta.THRESHOLDS["L4_solver"]
    assert X.shape == (40, 3)
    assert info["certified"] and metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_n4_density_times_k():
    A, B, orc, ref = problem(8000, 40, 1e4, 1e-3, k=10, density=0.05, seed=7)
    T = dict(SMALL, N4_density_k=0.4)
    X, info = meta.meta_lstsq(A, B, thresholds=T, seed=0)             # 0.05 * 10 >= 0.4
    assert info["leaf"] == "L4"
    X1, info1 = meta.meta_lstsq(A, B[:, :1], thresholds=T, seed=0)    # 0.05 * 1 < 0.4
    assert info1["leaf"] == "L5"
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13
    assert np.allclose(X[:, :1], X1, rtol=1e-6, atol=0)


# ------------------------------------------------------------- N5 / Leaves 5 and 6
@pytest.fixture(scope="module")
def sparse_easy():
    return problem(20000, 40, 1e1, 1e-6, density=0.01, seed=8)


@pytest.fixture(scope="module")
def sparse_hard():
    return problem(20000, 40, 1e8, 0.5, density=0.01, seed=9)


def test_leaf5_backward_mode_runs_spir_on_the_step0_sketch(sparse_easy):
    A, B, orc, ref = sparse_easy
    assert sp.issparse(A)
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L5" and info["solver"] == meta.SPIR
    assert info["solver_info"]["d"] == int(np.ceil(meta.THRESHOLDS["S0_gamma"] * 40))
    assert info["solver_info"]["zeta"] == meta.THRESHOLDS["S0_zeta"]
    assert info["certified"] and metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_n5_forward_mode_easy_problem_goes_to_leaf6(sparse_easy):
    A, B, orc, ref = sparse_easy
    X, info = meta.meta_lstsq(A, B, stability="forward", thresholds=SMALL, seed=0)
    assert info["leaf"] == "L6" and info["solver"] == meta.THRESHOLDS["L6_solver"]
    assert info["kappa_hat"] * info["r_hat"] < meta.THRESHOLDS["N5"]
    assert info["r_hat"] == pytest.approx(1e-6, rel=0.5)              # r_hat tracks ||r*|| / ||b||
    met = metrics(orc, B, X, ref)
    assert met["FE"] <= 1e-10


def test_n5_forward_mode_hard_problem_goes_to_leaf5(sparse_hard):
    A, B, orc, ref = sparse_hard
    X, info = meta.meta_lstsq(A, B, stability="forward", thresholds=SMALL, seed=0)
    assert info["leaf"] == "L5" and info["solver"] == meta.SPIR
    assert info["kappa_hat"] * info["r_hat"] >= meta.THRESHOLDS["N5"]
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_kappa_hat_is_within_the_fact1_interval(sparse_hard):
    A, B, orc, ref = sparse_hard
    _, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    eta = 1 / np.sqrt(meta.THRESHOLDS["S0_gamma"])
    assert (1 - eta) / (1 + eta) <= info["kappa_hat"] / orc.kappa <= (1 + eta) / (1 - eta)


# ------------------------------------------------------------- N6 / fallback
def test_n6_failure_triggers_the_fallback(sparse_easy, monkeypatch):
    A, B, orc, ref = sparse_easy
    monkeypatch.setattr(rl, "spir", lambda A, B, **kw: (kw["sketch"]["x0"] * 1.001, dict(method="broken")))
    X, info = meta.meta_lstsq(A, B, thresholds=SMALL, seed=0)
    assert info["leaf"] == "L5" and info["fallback"]
    assert info["solver"] == meta.THRESHOLDS["fallback"]
    assert info["leaf_rho_over_u"] > meta.THRESHOLDS["N6"] >= info["rho_over_u"]
    assert info["certified"] and metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_solver_breakdown_is_treated_as_a_failed_certificate(monkeypatch):
    A, B, orc, ref = problem(4000, 40, 1e6, 1e-3, seed=6)

    def broken(*a, **kw):
        raise np.linalg.LinAlgError("Cholesky failed")
    monkeypatch.setattr(rl, "cqrrpt_lstsq", broken)
    X, info = meta.meta_lstsq(A, B, thresholds=dict(SMALL, L4_solver=meta.CQRRPT, fallback=meta.QR), seed=0)
    assert info["leaf"] == "L4" and info["fallback"] and info["solver"] == meta.QR
    assert metrics(orc, B, X, ref)["BE"] <= 1e-13


def test_fallback_is_not_rerun_when_it_is_the_leaf_solver():
    A, B, orc, ref = problem(300, 40, 1e6, 1e-3, seed=1)
    X, info = meta.meta_lstsq(A, B, thresholds=dict(N6=0.0, fallback=meta.QR))
    assert info["leaf"] == "L1" and not info["fallback"] and info["certified"] is False
    assert path_has(info, "uncertified")


def test_certificate_matches_its_definition():
    A, B, orc, ref = problem(1500, 20, 1e4, 1e-2, k=4, seed=11)
    X = np.linalg.lstsq(A, B, rcond=None)[0]
    X[:, 2] *= 1 + 1e-6                                   # spoil one column only
    nA = np.linalg.norm(A)
    R = B - A @ X
    per_col = [np.linalg.norm(A.T @ R[:, j]) / (nA * (nA * np.linalg.norm(X[:, j]) + np.linalg.norm(R[:, j])))
               for j in range(4)]
    assert meta.certificate(A, B, X) == pytest.approx(max(per_col), rel=1e-12)
    assert np.argmax(per_col) == 2 and per_col[2] > 1e3 * U > 1e3 * per_col[0] / 1e3
    assert meta.certificate(sp.csr_matrix(A), B, X) == pytest.approx(max(per_col), rel=1e-9)
    assert meta.certificate(A, B, np.full_like(X, np.nan)) == np.inf


# ------------------------------------------------------------- interface
def test_vector_and_block_right_hand_sides_agree(sparse_easy):
    A, B, orc, ref = sparse_easy
    x, info = meta.meta_lstsq(A, B[:, 0], thresholds=SMALL, seed=3)
    X, _ = meta.meta_lstsq(A, B, thresholds=SMALL, seed=3)
    assert x.shape == (40,) and X.shape == (40, 1)
    assert np.array_equal(x, X[:, 0])
    x2, _ = meta.meta_lstsq(A, B[:, 0], thresholds=SMALL, seed=3)
    assert np.array_equal(x, x2)                          # same seed, same answer
    assert set(info["timings"]) == {"step0", "solve", "certificate", "fallback", "total"}


def test_bad_arguments():
    A, B, _, _ = problem(300, 40, 1e2, 1e-3, seed=1)
    with pytest.raises(ValueError):
        meta.meta_lstsq(A, B, stability="sideways")
    with pytest.raises(ValueError):
        meta.meta_lstsq(A, B, tol=0.0)
    with pytest.raises(ValueError):
        meta.meta_lstsq(A[:30], B[:30])
    with pytest.raises(KeyError):
        meta.meta_lstsq(A, B, thresholds=dict(N7=1))


def test_describe_lists_every_node():
    text = meta.describe()
    for node in ("N1", "N2", "S0", "N3", "N4", "N5", "N6"):
        assert node in text


# ------------------------------------------------------------- measured thresholds, full-size shapes
def test_default_routing():
    """The unmodified thresholds send full-size problems to every leaf."""
    T = meta.THRESHOLDS
    n = int(max(T["N1_width"], 40))
    m = int(np.ceil(max(T["N1_aspect"], 2 * T["N2_ratio"] * 3 / n) * n))
    rng = np.random.default_rng(0)
    Ad = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    leaf = lambda A, **kw: meta.meta_lstsq(A, b[: A.shape[0]], seed=0, **kw)[1]["leaf"]      # noqa: E731
    assert leaf(Ad[: (m // 2)]) == "L1" or T["N1_aspect"] <= 1                 # not tall enough
    assert leaf(Ad[:, : n // 2]) == "L1" or T["N1_width"] <= n // 2            # too skinny
    assert leaf(Ad, tol=1.0) == "L2"
    assert leaf(Ad) == "L4"
    Adef = Ad.copy()
    Adef[:, -1] = Adef[:, 0] + Adef[:, 1]
    assert leaf(Adef) == "L3"
    dens = min(0.01, 0.5 * T["N4_density_k"], 0.5 * T["N4_density"])
    As = sp.random(m, n, density=dens, random_state=1, format="csr") + sp.eye(m, n, format="csr")
    assert leaf(As) == "L5"
    assert leaf(As, stability="forward") in ("L5", "L6")


def test_zero_column_routes_to_cqrrpt():
    """An all-zero column makes the Step-0 R exactly singular (the warm-start solve raises);
    N3 must treat that as rank deficiency, not crash (MNIST has 67 such columns)."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((4000, 40))
    A[:, 7] = 0.0
    b = rng.standard_normal(4000)
    for M in (A, sp.csr_matrix(A)):
        X, info = meta.meta_lstsq(M, b, thresholds=SMALL, seed=0)
        assert info["leaf"] == "L3" and info["kappa_hat"] == np.inf
        assert np.all(np.isfinite(X))
