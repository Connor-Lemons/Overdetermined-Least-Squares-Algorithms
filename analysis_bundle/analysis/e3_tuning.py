"""E3: are the published sketch-size / sparsity defaults right?  Time vs gamma (and zeta)
for SPIR, momentum and CQRRPT; accuracy vs time for sketch-and-solve.
2 threads, column-major A (Chebyshev regression), median of 3 after warm-up."""
import sys, json, time, numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0, "..")
import randls as rl
from problems import regression_problem

THREADS, REPS = 2, 3


def tmed(f, reps=REPS):
    f(0)
    ts, outs = [], []
    for r in range(reps):
        t0 = time.perf_counter(); o = f(r + 1); ts.append(time.perf_counter() - t0); outs.append(o)
    i = int(np.argsort(ts)[len(ts) // 2])
    return float(ts[i]), outs[i]


GAMMAS = [2, 3, 4, 6, 8, 12, 20, 40, 80, 160]
CQ_GAMMAS = [1.1, 1.25, 1.5, 2, 3, 4, 8]
SIZES = [(200_000, 200), (50_000, 200), (200_000, 400)]
SAS_GAMMAS = [1.5, 2, 4, 8, 16, 32, 64]
ZETAS = [1, 2, 4, 8, 16]

if __name__ == "__main__":
    out = dict(threads=THREADS, gamma=[], cqrrpt=[], sas=[], zeta=[])
    with threadpool_limits(THREADS):
        rl.SKETCH_THREADS = THREADS
        for (m, n) in SIZES:
            A, b, _ = regression_problem(m, n, "cheb", 1e-3, "uniform", seed=0)
            xq = rl.qr_lstsq(A, b)[0]
            tq, _ = tmed(lambda s: rl.qr_lstsq(A, b))
            for g in GAMMAS:
                if g * n > m / 2:
                    continue
                row = dict(m=m, n=n, gamma=g, t_qr=tq)
                for name, f in (("SPIR", rl.spir), ("Momentum", rl.iterative_sketch)):
                    t, (x, info) = tmed(lambda s: f(A, b, gamma=g, seed=s))
                    row[name] = dict(t=t, iters=info["iters"], fe_vs_qr=rl.forward_error(x, xq),
                                     timings={k: float(v) for k, v in info["timings"].items()})
                out["gamma"].append(row)
                print(f"m={m} n={n} gamma={g:>4}: SPIR {row['SPIR']['t']:.3f}s ({row['SPIR']['iters']} it)  "
                      f"Mom {row['Momentum']['t']:.3f}s ({row['Momentum']['iters']} it)  QR {tq:.3f}s", flush=True)
            for g in CQ_GAMMAS:
                t, (x, info) = tmed(lambda s: rl.cqrrpt_lstsq(A, b, gamma=g, seed=s))
                out["cqrrpt"].append(dict(m=m, n=n, gamma=g, t=t, t_qr=tq, fe_vs_qr=rl.forward_error(x, xq),
                                          timings={k: float(v) for k, v in info["timings"].items()}))
                print(f"m={m} n={n} CQRRPT gamma={g}: {t:.3f}s", flush=True)
            json.dump(out, open("results/e3_tuning.json", "w"), indent=1)
        # sketch-and-solve: accuracy vs cost (residual inflation), m=200k, n=200
        m, n = 200_000, 200
        A, b, _ = regression_problem(m, n, "cheb", 1e-2, "uniform", seed=1)
        xq = rl.qr_lstsq(A, b)[0]
        rq = np.linalg.norm(b - A @ xq)
        tq, _ = tmed(lambda s: rl.qr_lstsq(A, b))
        for g in SAS_GAMMAS:
            ts, rs = [], []
            for s in range(5):
                t0 = time.perf_counter(); x, _ = rl.sas(A, b, gamma=g, seed=s); ts.append(time.perf_counter() - t0)
                t = np.linalg.norm(A @ (x - xq)) / rq
                rs.append(t * t / (1 + np.sqrt(1 + t * t)))
            d = int(np.ceil(g * n))
            out["sas"].append(dict(gamma=g, t=float(np.median(ts)), t_qr=tq, rs=float(np.median(rs)),
                                   rs_all=[float(v) for v in rs], theory=float(np.sqrt(1 + n / (d - n - 1)) - 1)))
            print(f"SAS gamma={g}: {np.median(ts):.3f}s  RS {np.median(rs):.3f} (theory {np.sqrt(1 + n/(d-n-1)) - 1:.3f})", flush=True)
        # sparsity zeta: cost of the sketch, SPIR at gamma=12 (accuracy effects are in E4)
        A, b, _ = regression_problem(200_000, 200, "cheb", 1e-3, "uniform", seed=0)
        for z in ZETAS:
            t, (x, info) = tmed(lambda s: rl.spir(A, b, zeta=z, seed=s))
            out["zeta"].append(dict(zeta=z, t=t, iters=info["iters"],
                                    timings={k: float(v) for k, v in info["timings"].items()}))
            print(f"SPIR zeta={z}: {t:.3f}s ({info['iters']} it) apply_S {info['timings']['apply_S']:.3f}s", flush=True)
        json.dump(out, open("results/e3_tuning.json", "w"), indent=1)
