"""
validate_meta.py -- end-to-end check of meta.meta_lstsq on held-out problems.

    python validate_meta.py --threads all        (or --threads 1, or --quick)

The thresholds in meta.py were fitted on the grids of flowchart_discovery.py.  This script
draws problems the fit never saw (other shapes, condition numbers, densities, seeds), runs
the meta-solver next to the five fixed solvers with the same protocol and pass criteria
(flowchart_discovery.run_case), and reports for every problem

    leaf taken | meta time | fastest passing fixed solver | meta / best | meta passes?

and, over all problems, how each fixed "always use X" strategy compares.  Leaf-2 problems
(tol given) are judged by residual suboptimality RS <= tol instead of backward stability.
Output: <out>/meta_validation.csv and meta_validation.txt (--out, default results/flowchart_discovery).
Pass --thresholds results/<run>/thresholds.json to test the thresholds of a given sweep.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":                 # BLAS reads these when it is first loaded
    _a = sys.argv[1:]
    _T = next((_a[i + 1] for i, a in enumerate(_a) if a == "--threads" and i + 1 < len(_a)), "all")
    if _T != "all":
        for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[_v] = str(int(_T))

import argparse
import time

import numpy as np

import flowchart_discovery as fd
import meta
import randls as rl

FIXED = ("QR", "SPIR", "CQRRPT-LS", "IS-Momentum")


def problems(quick):
    """(label, kind, m, n, cond, rho, k, density, rank, tol, stability)"""
    s = 0.2 if quick else 1.0
    M = lambda m: int(m * s)            # noqa: E731
    return [
        ("short dense 3000x500",            "dense",  3000,    500, 1e5,  1e-4, 1,  1.0,   None, None, "backward"),
        ("skinny dense 150000x30",          "dense",  M(150000), 30, 1e3, 1e-2, 1,  1.0,   None, None, "backward"),
        ("mid dense 20000x100",             "dense",  M(20000), 100, 1e7, 1e-5, 1,  1.0,   None, None, "backward"),
        ("tall dense 150000x250",           "dense",  M(150000), 250, 1e6, 1e-4, 1, 1.0,   None, None, "backward"),
        ("tall dense 150000x250, tol 0.5",  "dense",  M(150000), 250, 1e6, 1e-1, 1, 1.0,   None, 0.5,  "backward"),
        ("tall dense 150000x250, tol 0.1",  "dense",  M(150000), 250, 1e6, 1e-1, 1, 1.0,   None, 0.1,  "backward"),
        ("tall dense 150000x250, tol 1e-3", "dense",  M(150000), 250, 1e6, 1e-1, 1, 1.0,   None, 1e-3, "backward"),
        ("dense 60000x300, k = 20",         "dense",  M(60000), 300, 1e9,  1e-7, 20, 1.0,  None, None, "backward"),
        ("dense 80000x250 kappa 1e11",      "dense",  M(80000), 250, 1e11, 1e-9, 1, 1.0,   None, None, "backward"),
        ("dense 80000x250 rank 200",        "dense",  M(80000), 250, 1e4,  1e-3, 1, 1.0,   200,  None, "backward"),
        ("dense 80000x250 kappa 1e15",      "dense",  M(80000), 250, 1e15, 1e-10, 1, 1.0,  None, None, "backward"),
        ("sparse 0.5% 150000x250",          "sparse", M(150000), 250, 1e5, 1e-4, 1, 0.005, None, None, "backward"),
        ("sparse 0.5% 150000x250, forward", "sparse", M(150000), 250, 1e2, 1e-8, 1, 0.005, None, None, "forward"),
        ("sparse 0.5% 150000x250, fwd hard", "sparse", M(150000), 250, 1e9, 0.3, 1, 0.005, None, None, "forward"),
        ("sparse 0.3% 200000x400, k = 4",   "sparse", M(200000), 400, 1e6, 1e-3, 4, 0.003, None, None, "backward"),
        ("sparse 2% 120000x400, k = 30",    "sparse", M(120000), 400, 1e4, 1e-3, 30, 0.02, None, None, "backward"),
        ("sparse 8% 100000x250",            "sparse", M(100000), 250, 1e3, 1e-2, 1, 0.08,  None, None, "backward"),
        ("sparse 1% 100000x250 rank 220",   "sparse", M(100000), 250, 1e3, 1e-3, 1, 0.01,  220,  None, "backward"),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--thresholds", default=None,
                    help="thresholds.json of a flowchart_discovery.py run (default: meta.THRESHOLDS)")
    cfg = ap.parse_args(argv)
    out = cfg.out or (fd.DEFAULT_OUT + ("_quick" if cfg.quick else ""))
    os.makedirs(out, exist_ok=True)
    fd.banner(cfg.threads)
    TO = meta.load_thresholds(cfg.thresholds) if cfg.thresholds else {}
    T = dict(meta.THRESHOLDS, **TO)
    lines = []

    def P(s=""):
        fd.log(s)
        lines.append(s)

    P(f"meta.meta_lstsq on held-out problems; thresholds: {cfg.thresholds or 'meta.THRESHOLDS'}")
    P("  " + meta.describe(TO).replace("\n", "\n  "))
    P()
    P(f"  {'problem':<34}{'leaf':<6}{'meta solver':<13}{'meta ms':>9}  {'best fixed (passing)':<24}{'meta/best':>10}"
      f"{'overhead':>10}  {'meta':<5}  fixed solvers that fail")
    rows, summary = [], []
    zeta = T["S0_zeta"]
    for i, (label, kind, m, n, cond, rho, k, dens, rank, tol, stab) in enumerate(problems(cfg.quick)):
        seed = 7000 + 13 * i
        A = (fd.dense_matrix(m, n, cond, rank=rank, seed=seed) if kind == "dense"
             else fd.sparse_matrix(m, n, dens, cond, rank=rank, seed=seed))
        orc = fd.Oracle(A)
        B, Xp = fd.make_rhs(orc, rho, k, seed=seed + 1)
        ref = fd.Ref(orc, B, Xp)
        infos = []

        def run_meta(A_, b_, s_, tol=tol, stab=stab):
            x, info = meta.meta_lstsq(A_, b_, tol=tol, stability=stab, seed=s_, thresholds=TO)
            infos.append(info)
            return x, info

        vs = fd.variants(zeta, sas=()) + [fd.VAR("meta", "META", None, None, run_meta)]
        if tol is not None:
            g = 1 + 1 / tol
            if g * n < m:
                vs.append(fd.VAR(f"SAS(g={g:g})", "SAS", g, T["L2_zeta"],
                                 lambda A_, b_, s_, g=g: rl.sas(A_, b_, gamma=g, zeta=T["L2_zeta"], seed=s_)))
        rs = fd.run_case("V", label, A, B, orc, ref, vs, reps=cfg.reps, seed0=seed)
        info = infos[-1]
        passes = (lambda r: r["RS"] <= tol) if tol is not None else (lambda r: bool(r["bstable"]))
        for r in rs:
            r.update(tol=tol, stability=stab, passed=bool(passes(r)), leaf="", meta_solver="")
        mrow = next(r for r in rs if r["family"] == "META")
        mrow.update(leaf=info["leaf"], meta_solver=info["solver"] + (" (fallback)" if info["fallback"] else ""))
        fixed = [r for r in rs if r["family"] != "META"]
        best = min((r for r in fixed if r["passed"] and np.isfinite(r["time_ms"])),
                   key=lambda r: r["time_ms"], default=None)
        same = min((r for r in fixed if r["family"] == info["solver"] and np.isfinite(r["time_ms"])),
                   key=lambda r: r["time_ms"], default=None)
        ratio = mrow["time_ms"] / best["time_ms"] if best else np.nan
        over = mrow["time_ms"] / same["time_ms"] if same else np.nan
        fails = sorted({f for f in FIXED if not any(r["passed"] for r in fixed if r["family"] == f)})
        best_s = f"{best['variant']} {best['time_ms']:.4g}" if best else "none passes"
        P(f"  {label:<34}{info['leaf']:<6}{mrow['meta_solver']:<13}{mrow['time_ms']:>9.4g}  {best_s:<24}"
          f"{ratio:>9.2f}x{over:>9.2f}x  {'pass' if mrow['passed'] else 'FAIL':<5}  {', '.join(fails) or '-'}")
        fam_t = {}
        for f in FIXED:
            ok = [r["time_ms"] for r in fixed if r["family"] == f and r["passed"] and np.isfinite(r["time_ms"])]
            fam_t[f] = min(ok) if ok else np.inf
        summary.append(dict(label=label, leaf=info["leaf"], meta=mrow["time_ms"] if mrow["passed"] else np.inf,
                            best=best["time_ms"] if best else np.nan, solvable=best is not None, **fam_t))
        rows.extend(rs)
        del A, B, orc, ref

    fd.save_csv(out, "meta_validation", rows)
    P()
    P("  strategy            passes   geometric-mean time / fastest passing fixed solver (over the problems it passes)   worst")
    solv = [s for s in summary if s["solvable"]]
    for name in ("meta",) + FIXED:
        t = np.array([s[name] / s["best"] for s in solv])
        ok = np.isfinite(t)
        P(f"  {('meta_lstsq' if name == 'meta' else 'always ' + name):<20}{ok.sum():>3}/{len(solv):<4}"
          f"{np.exp(np.mean(np.log(t[ok]))) if ok.any() else np.nan:>10.2f}x{'':<70}{t[ok].max() if ok.any() else np.nan:>8.2f}x")
    uns = [s["label"] for s in summary if not s["solvable"]]
    if uns:
        P(f"  problems on which no fixed solver passes (excluded above): {', '.join(uns)}")
    P("  ('overhead' = meta time / time of the same solver called directly: Step 0 + the N6 certificate.)")
    with open(os.path.join(out, "meta_validation.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    fd.log(f"total {time.perf_counter() - t0:.0f} s")
