# Validation of `randls.py` (18.335 final project)

Goal: the numbers we report should reflect the **mathematics of the algorithms**, not
artifacts of the test problems, the metrics, or the Python implementation.
Scripts: `validation/v1_metrics.py`, `validation/v2_theory.py`, `validation/v3_timing.py`;
regression tests: `python -m pytest -q test_randls.py` (27 tests, ~5 s).
Machine for the numbers below: 2 cores, OpenBLAS, numpy 2.5 / scipy 1.18.

## 1. Metrics and ground truth

| Check | Result | Consequence |
|---|---|---|
| Karlson-Walden backward-error estimate vs the **exact** Walden-Karlson-Sun formula (15 cases, BE from 1e-17 to 1e-6) | ratio 0.87-1.00 | `backward_error_kw` is trustworthy |
| Generator's `x_true` vs exact LS solution of the **stored** (rounded) A, b | hard case (kappa=1e10, r=1e-3): **8.6e-2 apart**; kappa=1e10, r=1e-10: 4.6e-9 | `x_true` is NOT a valid reference on hard problems. Earlier forward errors there measured generator noise. |
| `exact_reference` (A^T A, A^T b formed exactly with Python integers, solved in multiprecision) vs pure rational arithmetic | identical | Use it for all accuracy work (m n^2 <= ~1e8). |
| 80-bit long-double refinement as a reference | fine for kappa^2 u_ld ‖r‖ small; stalls at 1e-4 on the hard case | used only for large timing problems (`reference()` chooses) |
| Residual suboptimality via ‖r(x)‖ - ‖r*‖ | cancellation: values like -1e-11 (impossible) | replaced by `rs_exact` using ‖r(x)‖² = ‖r*‖² + ‖A(x-x*)‖² (always >= 0) |

Forward errors are now reported as **FE / [u(kappa + kappa² ‖r‖/(‖A‖‖x‖))]**: O(1) or less means "as accurate as a backward stable solver can be".

## 2. Algorithms vs theory (all agree)

* **Sketch distortion** of sparse sign sketches on incoherent bases matches the Gaussian prediction sqrt(n/d) for every zeta in {1,2,4,8} and gamma in [1.25, 20].
  On a **coherent** basis: zeta=1 fails completely (distortion 1.0 = lost directions) at every gamma; zeta=2 is far off; zeta=4 mildly worse (0.28 vs 0.22 at gamma=20); zeta=8 matches. Justifies the papers' zeta=8 (and shows CQRRPT's zeta=4 default is close to the edge).
* **Convergence rates** (m=20000, n=100): momentum contracts at 0.495 / 0.288 / 0.221 per iteration for gamma = 4 / 12 / 20 vs theory eta = 0.500 / 0.289 / 0.224. SPIR's CG: 0.434 / 0.270 / 0.212 (slightly faster, as CG adapts to the actual spectrum).
* **SAS residual inflation** vs Gaussian formula sqrt(1 + n/(d-n-1)) - 1: within one standard deviation for gamma = 1.5-10 and zeta = 1 or 8.
* **Stability claims reproduced** (exact reference, 5 sketch seeds): FE/scale <= 1 for SPIR, momentum, CQRRPT-LS, QR on all four (kappa, ‖r‖) cases; backward error on the hard case: SPIR 2e-17, QR 6e-17, CQRRPT 5e-17, **momentum 2.5e-12** (forward but not backward stable, as Epperly 2024 states).
* **SPIR stopping rule** (our simplification of the paper's): identical FE and BE to running CG for 60 iterations with no tolerance.
* **Momentum iteration count**: after convergence the error fluctuates at the stability floor (bounded, ≤ 0.26 vs scale 11 over 400 iterations); no drift.

### Algorithmic findings worth a place in the report
1. **Coherent matrices + sparse sketches** (m=20000, n=100, kappa=1e6), FE/scale:

   | zeta | momentum (gamma=20) | SPIR (gamma=12) | CQRRPT (gamma=1.25) |
   |---|---|---|---|
   | 1 | diverges | 5e-4 | wrong rank (46/100), 1e10 |
   | 2 | diverges | 1e-2 | wrong rank (90/100) |
   | 4 | 0.63 | 2e-2 | 0.48 |
   | 8 | 7e-3 | 1e-2 | 0.55 |

   Mechanism: a poor sketch leaves a few badly scaled directions. CG (Krylov) handles a few
   outlying eigenvalues with a few extra iterations; heavy ball with fixed (alpha, beta) assumes
   every eigenvalue is inside the eta-interval and leaves its convergence region; CQRRPT reads
   the rank off the sketch, so lost directions become a wrong rank.
2. **CQRRPT rank tolerance.** The paper's stage-1 rule (tail of R_sk <= u max|R_sk|) misses rank
   deficiency that holds only up to rounding (rank-40 matrix detected as rank 50, solution norm
   6e10): preconditioning rescales the u-level noise columns into well-conditioned ones, so neither
   Cholesky nor the stage-2 check sees them. A numpy-style tolerance max(d,n)·eps fixes it
   (default in `cqrrpt_lstsq`; `stage1_rtol="paper"` reproduces the paper). LAPACK `gelsy` at
   scipy's default tolerance also misses it.

## 3. Timing: implementation artifacts found and removed

| Artifact | Effect | Fix |
|---|---|---|
| scipy's `dgels` wrapper uses the minimum LAPACK workspace -> unblocked Householder | QR baseline 2.5x too slow (made randomized methods look better) | query optimal `lwork` |
| Test matrices were row-major (C order) | OpenBLAS gemv on 2 threads: A^T(Av) 25.5 ms row-major vs 9.4 ms column-major (2.7x); iterative methods penalized | problems are column-major (LAPACK-native) for every method |
| scipy sparse-times-dense copies column-major A and is single-threaded | sketch 136 ms -> 70 ms | blocked, threaded `_apply_sketch` (GIL released) |
| Copies inside a method (QR's copy of A, CQRRPT's column gather) | must count the same for all | all copies are timed; column gather on column-major A is cheap |
| Timing methodology | best-of-3 hides variance | warm-up + median [min] over sketch seeds; BLAS and sketch threads set together |

Result at m=100,000, n=200, kappa=1e8 (2 threads): QR 0.74 s, SVD 0.65 s, **SPIR 0.51 s, momentum 0.57 s, CQRRPT-LS 0.31 s**, SAS 0.12 s (inaccurate). Before the fixes the iterative methods merely tied QR.

Per-iteration cost now runs at the memory-bandwidth limit (two passes over A, ~9 ms at 2 threads), as the flop/byte analysis predicts.

### Remaining implementation limitation (state it in the report)
Applying the sparse sketch runs at ~3-4 GFLOP/s (scipy's generic sparse kernel). It is ~20% of SPIR/momentum time and ~1/3 of CQRRPT time at this size. A compiled kernel (C/numba) would shrink it; the asymptotic conclusions do not depend on it, but crossover points with QR will shift somewhat in favor of the randomized methods. Final timings should be run on a machine with more cores, with `experiments.timing(threads=...)`.

## 4. Size crossover vs Householder QR (validation/v4_crossover.py, 2 threads)

Speedup t(QR)/t(method):

|      m |   n | SPIR | momentum | CQRRPT |
|-------:|----:|-----:|---------:|-------:|
| 10,000 | 25–400 | 0.3–0.5 | 0.3–0.6 | 0.5–1.0 |
| 50,000 | 100 | 0.46 | 0.47 | 0.81 |
| 50,000 | 200 | 0.95 | 0.96 | 1.72 |
| 50,000 | 400 | 1.14 | 1.07 | 1.73 |
| 200,000 | 50 | 0.77 | 0.63 | 0.98 |
| 200,000 | 100 | 1.35 | 1.65 | 3.27 |
| 200,000 | 200 | 1.50 | 1.58 | 3.34 |
| 200,000 | 400 | 1.36 | 1.49 | 1.92 |

Cost model: QR ~ 2mn^2 (BLAS-3); SPIR/momentum ~ 2*zeta*mn + 2*gamma*n^3 + k*4mn (memory-bound passes, k ~ 30).
Flop ratio ~ n/(zeta + 2k) ~ n/70 when m >> gamma*n; memory-bound iterations cost another ~2-3x per flop,
so break-even near n ~ 150-200 on this machine, provided m/n >~ 100 and the matrix is >~ 10^7 entries.
