"""E4: robustness on the application problems.
(a) coherent data (clustered sampling, Chebyshev n=20): every method x sparsity zeta.
(b) numerically rank-deficient fit (clustered sampling, Chebyshev n=50, kappa ~ 3e16)."""
import sys, json, warnings, numpy as np
sys.path.insert(0, "..")
import randls as rl
from experiments import exact_reference, fe_scale, residual_norm_ld
from problems import family_problem, diagnostics

out = dict(coherent=[], rankdef=[])
M = 20000
A, b, meta = family_problem("cheb-clustered", M)
d = diagnostics(A, b)
xe = exact_reference(A, b)
rn = residual_norm_ld(A, b, xe)
scale = fe_scale(d["kappa"], rn / (np.linalg.norm(A, 2) * np.linalg.norm(xe)))
print(f"(a) coherent: kappa={d['kappa']:.1e}, coherence {d['coherence']:.0f} of max {M // meta['n']}")
METHODS = {
    "SAS":      lambda z, s: rl.sas(A, b, zeta=z, seed=s),
    "Momentum": lambda z, s: rl.iterative_sketch(A, b, zeta=z, seed=s),
    "SPIR":     lambda z, s: rl.spir(A, b, zeta=z, seed=s),
    "CQRRPT":   lambda z, s: rl.cqrrpt_lstsq(A, b, zeta=z, seed=s),
}
for z in (1, 2, 4, 8):
    for name, f in METHODS.items():
        fe, it, rk = [], [], []
        for s in range(10):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    x, info = f(z, s)
                    e = rl.forward_error(x, xe) / scale
                    fe.append(e if np.isfinite(e) else np.inf)
                    it.append(info.get("iters", 0)); rk.append(info.get("rank", meta["n"]))
                except Exception:
                    fe.append(np.inf); it.append(-1); rk.append(-1)
        ok = float(np.mean(np.array(fe) < 10))          # "accurate": within 10x of the conditioning scale
        out["coherent"].append(dict(zeta=z, method=name, fe_rel=[float(v) for v in fe], success=ok,
                                    iters=it, rank=rk))
        print(f"  zeta={z} {name:<9} success {ok:4.0%}   median FE/scale {np.median(fe):.1e}   "
              f"median iters {int(np.median(it))}" + (f"   ranks {sorted(set(rk))}" if name == "CQRRPT" else ""))

A, b, meta = family_problem("cheb-clustered-rd", M)
d = diagnostics(A, b)
xs = np.linalg.lstsq(A, b, rcond=None)[0]               # truncated-SVD (min-norm) reference
r_opt = residual_norm_ld(A, b, xs)
print(f"(b) rank-deficient: kappa={d['kappa']:.1e}; SVD numerical rank {np.linalg.matrix_rank(A)} of {meta['n']}")
RD = {
    "SVD (gelsd)": lambda s: rl.svd_lstsq(A, b),
    "QR (dgels)":  lambda s: rl.qr_lstsq(A, b),
    "SAS":         lambda s: rl.sas(A, b, seed=s),
    "Momentum":    lambda s: rl.iterative_sketch(A, b, seed=s),
    "SPIR":        lambda s: rl.spir(A, b, seed=s),
    "CQRRPT":      lambda s: rl.cqrrpt_lstsq(A, b, seed=s),
}
for name, f in RD.items():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, info = f(0)
    rs = (residual_norm_ld(A, b, x) - r_opt) / r_opt
    nx = np.linalg.norm(x) / np.linalg.norm(xs)
    out["rankdef"].append(dict(method=name, rs=float(rs), xnorm_ratio=float(nx), rank=info.get("rank")))
    print(f"  {name:<12} residual vs optimum {rs:+.1e}   ||x||/||x_minnorm|| {nx:.1e}" +
          (f"   rank {info['rank']}" if "rank" in info else ""))
json.dump(out, open("results/e4_robustness.json", "w"), indent=1)
