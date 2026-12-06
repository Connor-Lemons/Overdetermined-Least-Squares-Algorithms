"""V2: do the implementations behave as the theory says they should?"""
import sys, numpy as np
sys.path.insert(0, "..")
import randls as rl
from experiments import random_ls_problem, exact_reference, rs_exact, residual_norm_ld

def orth_basis(m, n, coherent, seed):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((m, n))
    if coherent:
        G *= 1e-6; G[:n, :n] += np.eye(n)
    return np.linalg.qr(G)[0]

def distortion(SU):
    s = np.linalg.svd(SU, compute_uv=False)
    return max(1 - s[-1], s[0] - 1), s[0] / s[-1]

if __name__ == "__main__":
    m, n, T = 20000, 100, 5
    print(f"(a) empirical distortion of sparse sign sketches on an orthonormal basis (m={m}, n={n});"
          f" median over {T} draws.  Gaussian theory: eta ~ sqrt(n/d)")
    print(f"  {'gamma':>6}{'sqrt(n/d)':>11}" + "".join(f"{'z='+str(z):>9}{'coh':>7}" for z in (1, 2, 4, 8)))
    for g in (1.25, 2, 4, 12, 20):
        d = int(np.ceil(g * n)); row = f"  {g:6}{np.sqrt(n/d):11.3f}"
        for z in (1, 2, 4, 8):
            for coh in (False, True):
                U = orth_basis(m, n, coh, 0)
                e = [distortion(rl.sparse_sign(d, m, z, seed=t) @ U)[0] for t in range(T)]
                row += f"{np.median(e):{9 if not coh else 7}.3f}"
        print(row)

    print("\n(b) convergence rate per iteration vs theory eta = sqrt(n/d)   [m=20000, n=100, cond=1e6, |r|=1e-6]")
    A, b, _, _ = random_ls_problem(20000, 100, 1e6, 1e-6, seed=2)
    xe = exact_reference(A, b)
    for g in (4, 12, 20):
        x, info = rl.iterative_sketch(A, b, gamma=g, seed=1, return_history=True, x_true=xe, iters=60)
        h = np.array(info["history"]); k = np.nonzero(h < 1e3 * h.min())[0][0]  # end of linear phase
        rate_m = (h[k] / h[2]) ** (1 / (k - 2)) if k > 4 else np.nan
        x, info = rl.spir(A, b, gamma=g, seed=1, return_history=True, rtol=0.0, maxit=60)
        c = np.array(info["cg_history"][0]); j = np.nonzero(c < 1e-13)[0]; j = j[0] if len(j) else len(c) - 1
        rate_cg = (c[j] / c[1]) ** (1 / (j - 1))
        U = orth_basis(20000, 100, False, 0); d = int(np.ceil(g * 100))
        eta_emp = distortion(rl.sparse_sign(d, 20000, 8, seed=1) @ U)[0]
        print(f"  gamma={g:>3}: eta theory={np.sqrt(1/g):.3f}  eta measured(sketch)={eta_emp:.3f}   "
              f"momentum rate={rate_m:.3f}   SPIR-CG rate={rate_cg:.3f}")

    print("\n(c) SAS residual inflation vs Gaussian formula sqrt(1 + n/(d-n-1)) - 1   [m=20000, n=100, 20 seeds]")
    A, b, _, _ = random_ls_problem(20000, 100, 1e4, 1e-2, seed=4)
    xe = exact_reference(A, b); rn = residual_norm_ld(A, b, xe)
    for g in (1.5, 2, 4, 10):
        d = int(np.ceil(g * 100)); th = np.sqrt(1 + 100 / (d - 101)) - 1
        for z in (1, 8):
            v = [rs_exact(A, rl.sas(A, b, gamma=g, zeta=z, seed=s)[0], xe, rn) for s in range(20)]
            print(f"  gamma={g:>4} zeta={z}: mean RS={np.mean(v):.3f} (sd {np.std(v):.3f})   Gaussian theory={th:.3f}")

    print("\n(d) SPIR stopping rule vs running CG to 60 iters with no tolerance   [m=4000, n=50]")
    for cond, res in [(1e10, 1e-3), (1e12, 1e-6), (1e4, 1e-1)]:
        A, b, _, _ = random_ls_problem(4000, 50, cond, res, seed=0)
        xe = exact_reference(A, b); svd = np.linalg.svd(A, full_matrices=False)
        out = []
        for kw in (dict(), dict(rtol=0.0, maxit=60)):
            x, info = rl.spir(A, b, seed=1, **kw)
            out.append((rl.forward_error(x, xe), rl.backward_error_kw(A, b, x, svd), info["inner_iters"]))
        print(f"  cond={cond:.0e} |r|={res:.0e}: rule  FE={out[0][0]:.1e} BE={out[0][1]:.1e} it={out[0][2]}"
              f"   |  60-iter  FE={out[1][0]:.1e} BE={out[1][1]:.1e}")

    print("\n(e) momentum: default iteration count vs 3x more   [m=4000, n=50]")
    for cond, res in [(1e10, 1e-3), (1e4, 1e-1)]:
        A, b, _, _ = random_ls_problem(4000, 50, cond, res, seed=0)
        xe = exact_reference(A, b)
        x1, i1 = rl.iterative_sketch(A, b, seed=1)
        x3, _ = rl.iterative_sketch(A, b, seed=1, iters=3 * i1["iters"])
        print(f"  cond={cond:.0e}: {i1['iters']} iters FE={rl.forward_error(x1, xe):.1e};  {3*i1['iters']} iters FE={rl.forward_error(x3, xe):.1e}")
