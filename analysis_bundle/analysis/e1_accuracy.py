"""E1: accuracy and stability of each method on the application problems."""
import sys, json, warnings, numpy as np
sys.path.insert(0, "..")
import randls as rl
from experiments import exact_reference, fe_scale, rs_exact, residual_norm_ld
from problems import family_problem, diagnostics

M = 20000
FAMS = ["cheb", "kernel-lownoise", "kernel-highnoise", "mono", "cheb-clustered"]
SOLVERS = {
    "QR":       lambda A, b, s: rl.qr_lstsq(A, b),
    "SAS":      lambda A, b, s: rl.sas(A, b, seed=s),
    "Momentum": lambda A, b, s: rl.iterative_sketch(A, b, seed=s),
    "SPIR":     lambda A, b, s: rl.spir(A, b, seed=s),
    "CQRRPT":   lambda A, b, s: rl.cqrrpt_lstsq(A, b, seed=s),
}
SEEDS = 5
out = {}
for fam in FAMS:
    A, b, meta = family_problem(fam, M)
    d = diagnostics(A, b)
    xe = exact_reference(A, b)
    rn = residual_norm_ld(A, b, xe)
    scale = fe_scale(d["kappa"], rn / (np.linalg.norm(A, 2) * np.linalg.norm(xe)))
    svd = np.linalg.svd(A, full_matrices=False)
    res = dict(meta=meta, diag=d, fe_scale=scale, methods={})
    print(f"\n{fam}: kappa={d['kappa']:.1e} relres={d['rel_resid']:.1e} coh={d['coherence']:.0f}/{M//meta['n']}  FE scale={scale:.1e}")
    for name, f in SOLVERS.items():
        rows = []
        for s in ([0] if name == "QR" else range(SEEDS)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x, info = f(A, b, 100 + s)
            rows.append(dict(fe=rl.forward_error(x, xe), fe_rel=rl.forward_error(x, xe) / scale,
                             rs=rs_exact(A, x, xe, rn), be=rl.backward_error_kw(A, b, x, svd),
                             iters=info.get("iters", 0)))
        res["methods"][name] = rows
        med = {k: np.median([r[k] for r in rows]) for k in rows[0]}
        mx = {k: np.max([r[k] for r in rows]) for k in rows[0]}
        print(f"  {name:<9} FE/scale {med['fe_rel']:8.1e} [max {mx['fe_rel']:7.1e}]  RS {med['rs']:8.1e}  "
              f"BE {med['be']:8.1e} [max {mx['be']:7.1e}]  iters {int(med['iters'])}")
    out[fam] = res
json.dump(out, open("results/e1_accuracy.json", "w"), indent=1, default=float)
