"""E5: evaluate the recommender against an oracle that runs every method."""
import sys, json, time, warnings, numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0, "..")
import randls as rl
from experiments import refined_reference, fe_scale
from problems import family_problem, diagnostics
from recommender import solve

THREADS = 2
SUITE = [("cheb", 20_000, 50), ("cheb", 100_000, 100), ("cheb", 200_000, 200),
         ("kernel-lownoise", 20_000, 50), ("kernel-lownoise", 100_000, 100), ("kernel-lownoise", 200_000, 200),
         ("kernel-highnoise", 20_000, 50), ("kernel-highnoise", 100_000, 100), ("kernel-highnoise", 200_000, 200),
         ("mono", 20_000, 16), ("mono", 200_000, 16),
         ("cheb-clustered", 20_000, 20), ("cheb-clustered", 200_000, 20)]
METHODS = {
    "QR": lambda A, b: rl.qr_lstsq(A, b),
    "SAS": lambda A, b: rl.sas(A, b, gamma=12, zeta=8, seed=12345),
    "Momentum": lambda A, b: rl.iterative_sketch(A, b, seed=1),
    "SPIR": lambda A, b: rl.spir(A, b, seed=1),
    "CQRRPT": lambda A, b: rl.cqrrpt_lstsq(A, b, seed=1),
    "CQRRPT+IR": lambda A, b: rl.cqrrpt_lstsq(A, b, seed=1, refine=True),
}
TAU = 0.1


def tmed(f, reps=3):
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


rows = []
with threadpool_limits(THREADS):
    rl.SKETCH_THREADS = THREADS
    for fam, m, n in SUITE:
        A, b, _ = family_problem(fam, m, n)
        dg = diagnostics(A, b)
        xr = refined_reference(A, b)
        nA = np.linalg.norm(A, 2)
        rr = np.linalg.norm(b - A @ xr)
        scale = fe_scale(dg["kappa"], rr / (nA * np.linalg.norm(xr)))
        svd = np.linalg.svd(A, full_matrices=False)
        res = {}
        for name, f in METHODS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t, (x, _) = tmed(lambda: f(A, b))
            t2 = np.linalg.norm(A @ (x - xr)) / rr
            res[name] = dict(t=t, rs=float(t2 * t2 / (1 + np.sqrt(1 + t2 * t2))),
                             fe_rel=float(rl.forward_error(x, xr) / scale),
                             be=float(rl.backward_error_kw(A, b, x, svd)))
        ok = {"residual": lambda r: r["rs"] <= TAU,
              "forward": lambda r: r["fe_rel"] <= 10,
              "backward": lambda r: r["be"] <= 10 * rl.U_ROUND}
        for target in ("residual", "forward", "backward"):
            good = {k: v["t"] for k, v in res.items() if ok[target](v)}
            oracle = min(good, key=good.get)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t_rec, (x, diag) = tmed(lambda: solve(A, b, target, TAU))      # decide + solve, end to end
            choice = diag["choice"]
            t2 = np.linalg.norm(A @ (x - xr)) / rr
            mine = dict(rs=float(t2 * t2 / (1 + np.sqrt(1 + t2 * t2))),
                        fe_rel=float(rl.forward_error(x, xr) / scale), be=float(rl.backward_error_kw(A, b, x, svd)))
            row = dict(family=fam, m=m, n=n, target=target, kappa=dg["kappa"], theta_hat=diag.get("theta_hat"),
                       oracle=oracle, t_oracle=good[oracle], choice=choice, success=bool(ok[target](mine)),
                       t_rec=t_rec, ratio=t_rec / good[oracle], t_qr=res["QR"]["t"],
                       qr_ok=bool(ok[target](res["QR"])), spir_t=res["SPIR"]["t"], spir_ok=bool(ok[target](res["SPIR"])),
                       reason=diag["reason"])
            rows.append(row)
            print(f"{fam:17} {m:>7}x{n:<4} {target:9} oracle={oracle:<10} choice={choice:<10} "
                  f"{'ok ' if row['success'] else 'FAIL'} time/oracle={row['ratio']:.2f}  QR/oracle={row['t_qr']/row['t_oracle']:.2f}"
                  f"  [{diag['reason']}]", flush=True)
        json.dump(rows, open("results/e5_recommender.json", "w"), indent=1, default=float)

r = np.array([x["ratio"] for x in rows]); q = np.array([x["t_qr"] / x["t_oracle"] for x in rows])
sp = np.array([x["spir_t"] / x["t_oracle"] for x in rows])
print(f"\nrecommender: success {np.mean([x['success'] for x in rows]):.0%}, time/oracle median {np.median(r):.2f}, "
      f"geo-mean {np.exp(np.mean(np.log(r))):.2f}, worst {r.max():.2f}")
print(f"always-QR:   success {np.mean([x['qr_ok'] for x in rows]):.0%}, time/oracle geo-mean {np.exp(np.mean(np.log(q))):.2f}")
print(f"always-SPIR: success {np.mean([x['spir_ok'] for x in rows]):.0%}, time/oracle geo-mean {np.exp(np.mean(np.log(sp))):.2f}")
