"""E2: when do randomized solvers beat Householder QR?  Timing sweep + machine constants
for the cost model.  2 threads (BLAS and sketch), column-major A, median of 3 after warm-up."""
import sys, json, time, numpy as np, scipy.linalg as sla
from threadpoolctl import threadpool_limits
sys.path.insert(0, "..")
import randls as rl
from problems import regression_problem

THREADS = 2
REPS = 3


def tmed(f, reps=REPS):
    f(0)
    ts = []
    for r in range(reps):
        t0 = time.perf_counter(); out = f(r + 1); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def machine_constants():
    """Bandwidth of a matrix-vector pass, BLAS-3 rates, sketch rate."""
    m, n = 200_000, 200
    rng = np.random.default_rng(0)
    A = np.asfortranarray(rng.standard_normal((m, n)))
    v, r = rng.standard_normal(n), rng.standard_normal(m)
    t_mv, _ = tmed(lambda s: A @ v, 7)
    t_rmv, _ = tmed(lambda s: A.T @ r, 7)
    t_syrk, _ = tmed(lambda s: sla.blas.dsyrk(1.0, A, trans=1), 3)
    S = rl.sparse_sign(12 * n, m, 8, seed=0)
    t_sk, _ = tmed(lambda s: rl._apply_sketch(S, A), 3)
    return dict(bw_pass=8 * m * n / ((t_mv + t_rmv) / 2),            # bytes/s per pass over A
                f3_syrk=m * n * n / t_syrk,                            # flop/s, BLAS-3
                sketch_rate=2 * 8 * m * n / t_sk)                      # flop/s at zeta=8


SOLVERS = {
    "QR": lambda A, b, s: rl.qr_lstsq(A, b),
    "SPIR": lambda A, b, s: rl.spir(A, b, seed=s),
    "Momentum": lambda A, b, s: rl.iterative_sketch(A, b, seed=s),
    "CQRRPT": lambda A, b, s: rl.cqrrpt_lstsq(A, b, seed=s),
    "SAS": lambda A, b, s: rl.sas(A, b, seed=s),
}

if __name__ == "__main__":
    out = dict(threads=THREADS, runs=[])
    with threadpool_limits(THREADS):
        rl.SKETCH_THREADS = THREADS
        out["machine"] = machine_constants()
        print("machine:", {k: f"{v:.3g}" for k, v in out["machine"].items()}, flush=True)
        for m in (20_000, 50_000, 100_000, 200_000):
            for n in (50, 100, 200, 400):
                if m < 50 * n:
                    continue
                A, b, _ = regression_problem(m, n, "cheb", 1e-3, "uniform", seed=0)
                row = dict(m=m, n=n)
                for name, f in SOLVERS.items():
                    t, (x, info) = tmed(lambda s: f(A, b, s))
                    row[name] = dict(t=t, iters=info.get("iters", 0),
                                     timings={k: float(v) for k, v in info["timings"].items()})
                out["runs"].append(row)
                print(f"m={m:>7} n={n:>4}  QR {row['QR']['t']:.3f}s  " + "  ".join(
                    f"{k} x{row['QR']['t'] / row[k]['t']:.2f}" for k in SOLVERS if k != "QR"), flush=True)
                json.dump(out, open("results/e2_crossover.json", "w"), indent=1)
