"""V3: where does time go, and is it the algorithm or the implementation?"""
import sys, time, numpy as np, scipy.linalg as sla
from threadpoolctl import threadpool_limits
sys.path.insert(0, "..")
import randls as rl

def t(f, reps=5):
    f(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return np.median(ts)

m, n = 100_000, 200
rng = np.random.default_rng(0)
AC = rng.standard_normal((m, n)); AF = np.asfortranarray(AC)
v = rng.standard_normal(n); r = rng.standard_normal(m)
GB = m * n * 8 / 1e9
for th in (1, 2):
    with threadpool_limits(th):
        print(f"--- {th} thread(s); one pass over A = {GB:.2f} GB")
        for lay, A in (("C", AC), ("F", AF)):
            t1 = t(lambda: A @ v); t2 = t(lambda: A.T @ r)
            print(f"  [{lay}] A@v {t1*1e3:6.1f} ms ({GB/t1:4.1f} GB/s)   A.T@r {t2*1e3:6.1f} ms ({GB/t2:4.1f} GB/s)"
                  f"   two-pass A^T(A v) {1e3*(t1+t2):6.1f} ms")
        for B in (256, 1024, 4096):
            def fused(A=AC, B=B):
                out = np.zeros(n)
                for i in range(0, m, B):
                    blk = A[i:i + B]; out += blk.T @ (blk @ v)
                return out
            tf = t(fused); print(f"  [C] row-blocked one-pass A^T(A v), B={B:5d}: {tf*1e3:6.1f} ms")
        S = rl.sparse_sign(12 * n, m, 8, seed=0)
        ts = t(lambda: S @ AC, 3); tsf = t(lambda: S @ AF, 3)
        print(f"  sketch S@A (zeta=8, d=12n): C {ts*1e3:6.1f} ms, F {tsf*1e3:6.1f} ms   "
              f"({2*8*m*n/ts/1e9:.1f} GFLOP/s, scipy sparse = single-threaded)")
        tq = t(lambda: rl.qr_lstsq(AF, r), 3)
        tsyrk = t(lambda: sla.blas.dsyrk(1.0, AF, trans=1), 3)
        print(f"  dgels (incl. copy) {tq*1e3:6.0f} ms ({2*m*n*n/tq/1e9:.1f} GFLOP/s)   dsyrk {tsyrk*1e3:6.0f} ms "
              f"({m*n*n/tsyrk/1e9:.1f} GFLOP/s)")
        J = rng.permutation(n)
        print(f"  column gather A[:,J] (C) {t(lambda: AC[:, J],3)*1e3:5.0f} ms -> +asfortranarray "
              f"{t(lambda: np.asfortranarray(AC[:, J]),3)*1e3:5.0f} ms;  A.T[J].T {t(lambda: AC.T[J].T,3)*1e3:5.0f} ms;"
              f"  AF[:,J] {t(lambda: AF[:, J],3)*1e3:5.0f} ms")
