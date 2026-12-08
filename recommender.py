"""
recommender.py -- choose a least-squares method cheaply, before solving.

    recommend(A, b, target, tau=0.1) -> (choice, diagnostics)

target: 'residual' (residual within (1 + tau) of optimal), 'forward' (forward stable),
        or 'backward' (backward stable).
Uses only (i) the cost model with this machine's constants and (ii) one sketch of A
(the same sketch-and-factor step that SAS/SPIR/momentum start with):
    kappa_hat = kappa(R)                         ~ kappa(A) within (1+eta)/(1-eta)
    theta_hat = kappa_hat * rho / (||R||_2 ||x0||)  with rho = ||S(b - A x0)|| ~ ||r||
"""
import json, os, numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import randls as rl
from costmodel import predict, fit_qr_rate, calibrate_sketch

_here = os.path.dirname(__file__)
_e2 = json.load(open(os.path.join(_here, "results/e2_crossover.json")))
_e3 = json.load(open(os.path.join(_here, "results/e3_tuning.json")))
MC = _e2["machine"]
QFIT = fit_qr_rate(_e2["runs"])
SK = calibrate_sketch(_e2["runs"], _e3["zeta"])


def _overheads():
    """Fixed per-call overhead (Python, thread pools) from the smallest E2 runs."""
    small = [r for r in _e2["runs"] if r["m"] * r["n"] < 3e6]
    return {mth: max(0.0, float(np.median([r[mth]["t"] - predict(r["m"], r["n"], mth, MC, QFIT, sk=SK)
                                            for r in small]))) for mth in ("QR", "SPIR", "Momentum", "CQRRPT")}


OVH = _overheads()


def predicted_times(m, n):
    return {mth: predict(m, n, mth, MC, QFIT, sk=SK) + OVH[mth] for mth in ("QR", "SPIR", "Momentum", "CQRRPT")}


GAMMA_FRONT, ZETA_FRONT = 12, 8
RANK_TOL = 1 / (30 * rl.U_ROUND)      # same threshold SPIR's paper uses to switch on regularization
THETA_MAX = 100.0                     # momentum backward stable below this (E1b)
SAS_EXCESS = lambda n, d: np.sqrt(1 + n / (d - n - 1)) - 1   # predicted residual excess (Gaussian)


def solve(A, b, target="forward", tau=0.1):
    """
    Recommend a method and run it.  Returns x, info (choice, reason, diagnostics).

      1. residual target, and the sketch is predicted cheaper than QR: sketch once; if the
         predicted SAS residual excess <= tau, the sketch-and-solve answer is returned.
      2. cost model (machine constants + operation counts) ranks QR, CQRRPT(+1 refinement
         step), SPIR, momentum for this (m, n).  CQRRPT is always paired with one
         refinement step: alone it is accurate to ~10u (E1), with it to ~u.
      3. If QR or CQRRPT wins: run it (CQRRPT detects rank deficiency itself).
         If SPIR or momentum wins: sketch once (reused by the solver), then
           kappa_hat > 1/(30u)            -> CQRRPT+IR instead (numerically rank deficient)
           target backward & theta_hat > 100 -> SPIR instead of momentum.
    """
    m, n = A.shape
    pt = predicted_times(m, n)
    pt["CQRRPT+IR"] = pt.pop("CQRRPT") + 2 * 8 * m * n / MC["bw_pass"]
    info = dict(predicted=pt)
    front = None
    if target == "residual" and pt["QR"] > predict(m, n, "SAS", MC, QFIT, sk=SK, gamma=GAMMA_FRONT, zeta=ZETA_FRONT):
        d = GAMMA_FRONT * n
        front = rl.sketch_and_factor(A, b, d, ZETA_FRONT, seed=12345)
        if SAS_EXCESS(n, d) <= tau:
            return front["x0"], dict(info, choice="SAS", reason="predicted SAS residual excess <= tau")
    order = sorted(pt, key=pt.get)
    choice = order[0]
    reason = "cost model"
    if choice in ("SPIR", "Momentum"):
        if front is None:
            front = rl.sketch_and_factor(A, b, GAMMA_FRONT * n, ZETA_FRONT, seed=12345)
        s = np.linalg.svd(front["R"], compute_uv=False)
        kappa_hat = s[0] / s[-1]
        theta_hat = kappa_hat * front["rho"] / (s[0] * np.linalg.norm(front["x0"]))
        info.update(kappa_hat=float(kappa_hat), theta_hat=float(theta_hat))
        if kappa_hat > RANK_TOL:
            choice, reason = "CQRRPT+IR", "kappa_hat > 1/(30u): rank deficient"
        elif choice == "Momentum" and target == "backward" and theta_hat > THETA_MAX:
            choice, reason = "SPIR", "theta_hat > 100: momentum not backward stable"
    info.update(choice=choice, reason=reason)
    if choice == "QR":
        x, _ = rl.qr_lstsq(A, b)
    elif choice == "CQRRPT+IR":
        x, ci = rl.cqrrpt_lstsq(A, b, refine=True, seed=1)
        info["rank"] = ci["rank"]
    elif choice == "SPIR":
        x, _ = rl.spir(A, b, front=front)
    else:
        x, _ = rl.iterative_sketch(A, b, front=front)
    return x, info
