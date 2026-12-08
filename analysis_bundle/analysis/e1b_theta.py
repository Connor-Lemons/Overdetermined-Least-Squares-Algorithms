"""E1b: does theta = kappa*||r||/(||A|| ||x||) predict momentum's backward error?"""
import sys, json, numpy as np
sys.path.insert(0, "..")
import randls as rl
from experiments import random_ls_problem
rows = []
for cond in (1e4, 1e7, 1e10):
    for res in (1e-9, 1e-6, 1e-3, 1e-1):
        A, b, x, _ = random_ls_problem(4000, 50, cond, res, seed=1)   # ||A||=||x||=1
        svd = np.linalg.svd(A, full_matrices=False)
        theta = cond * res
        bm = np.median([rl.backward_error_kw(A, b, rl.iterative_sketch(A, b, seed=t)[0], svd) for t in range(3)])
        bs = np.median([rl.backward_error_kw(A, b, rl.spir(A, b, seed=t)[0], svd) for t in range(3)])
        bq = rl.backward_error_kw(A, b, rl.qr_lstsq(A, b)[0], svd)
        rows.append(dict(cond=cond, res=res, theta=theta, be_mom=bm, be_spir=bs, be_qr=bq))
        print(f"kappa={cond:.0e} |r|={res:.0e} theta={theta:.0e}: momentum {bm:.1e}  SPIR {bs:.1e}  QR {bq:.1e}")
t = np.log10([r["theta"] for r in rows if r["theta"] > 1]); y = np.log10([r["be_mom"] for r in rows if r["theta"] > 1])
p = np.polyfit(t, y, 1); print(f"fit for theta>1: log10 BE = {p[0]:.2f} log10 theta + {p[1]:.2f}")
json.dump(dict(rows=rows, fit=list(p)), open("results/e1b_theta.json", "w"), indent=1)
