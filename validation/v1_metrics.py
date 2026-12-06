"""V1: is the backward-error estimate right, and is x_true a valid ground truth?"""
import sys, numpy as np, scipy.linalg as sla
sys.path.insert(0, "..")
import randls as rl
from experiments import random_ls_problem

LD = np.longdouble

def exact_backward_error(A, b, x):
    """Walden-Karlson-Sun exact normwise backward error (perturb A only), / ||A||_F:
       min{ phi, sigma_min([A, phi*(I - r r^T/||r||^2)]) },  phi = ||r||/||x||."""
    r = b - A @ x
    phi = np.linalg.norm(r) / np.linalg.norm(x)
    P = np.eye(len(b)) - np.outer(r, r) / (r @ r)
    smin = np.linalg.svd(np.hstack([A, phi * P]), compute_uv=False)[-1]
    return min(phi, smin) / np.linalg.norm(A)

def reference_solution(A, b, steps=8):
    """LS solution of the *stored* (A,b): Bjorck augmented-system refinement,
       residuals in 80-bit long double, corrections via double-precision QR."""
    Q, R = np.linalg.qr(A)
    AL, bL = A.astype(LD), b.astype(LD)
    x = sla.solve_triangular(R, Q.T @ b).astype(LD)
    r = bL - AL @ x
    for _ in range(steps):
        f = (bL - r - AL @ x).astype(float)
        g = (-(AL.T @ r)).astype(float)
        a = sla.solve_triangular(R, g, trans="T")
        d = Q.T @ f
        dx = sla.solve_triangular(R, d - a)
        x += dx.astype(LD); r += (f - Q @ (d - a)).astype(LD)
    return x.astype(float), float(np.linalg.norm(dx) / np.linalg.norm(x.astype(float)))

if __name__ == "__main__":
    print("(a) Karlson-Walden estimate vs exact backward error  [m=300, n=20]")
    for cond, res in [(1e4, 1e-6), (1e8, 1e-3), (1e10, 1e-2)]:
        A, b, xt, rn = random_ls_problem(300, 20, cond, res, seed=3)
        svd = np.linalg.svd(A, full_matrices=False)
        cands = {"QR": rl.qr_lstsq(A, b)[0], "IS-mom": rl.iterative_sketch(A, b, gamma=10, seed=1)[0],
                 "SAS": rl.sas(A, b, seed=1)[0]}
        rng = np.random.default_rng(0)
        for s in (1e-12, 1e-6):
            cands[f"x*+{s:.0e}"] = xt + s * rng.standard_normal(20)
        print(f"  cond={cond:.0e} ||r*||={res:.0e}")
        for k, x in cands.items():
            kw, ex = rl.backward_error_kw(A, b, x, svd), exact_backward_error(A, b, x)
            print(f"    {k:<11} KW={kw:9.2e}  exact={ex:9.2e}  ratio={kw/ex:6.3f}")

    print("\n(b) generator x_true vs extended-precision reference for the stored (A,b)  [m=4000, n=50]")
    for cond, res in [(1e3, 1e-3), (1e10, 1e-10), (1e10, 1e-3)]:
        A, b, xt, rn = random_ls_problem(4000, 50, cond, res, seed=0)
        xr, last = reference_solution(A, b)
        resL = (A.astype(LD).T @ (b.astype(LD) - A.astype(LD) @ xr.astype(LD))).astype(float)
        bound = rl.U_ROUND * (cond + cond**2 * res)       # ||A||=||x||=1
        print(f"  cond={cond:.0e} ||r*||={res:.0e}:  ||x_true-x_ref||/||x_ref||={rl.forward_error(xt, xr):.1e}"
              f"  (conditioning scale u(k+k^2 |r|)={bound:.1e});  last step {last:.0e};  ||A^T r_ref||={np.linalg.norm(resL):.1e}")
