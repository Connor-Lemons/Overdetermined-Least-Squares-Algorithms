# Results Summary: Randomized Least-Squares Solvers on Regression Problems

*18.335 Final Project (Option 1).* This is the material the report's analysis sections draw on: what each experiment asks, what it found, and *why*. Figures are in `figures/` (PDF + PNG), LaTeX tables in `tables/`, raw data in `results/`. Every number here is reproducible with the scripts in `analysis/`.

**Hardware and software (state this in the report):** 2-core Intel Xeon @ 2.1 GHz cloud VM; numpy 2.5.3 / scipy 1.18.1 with OpenBLAS; 2 threads for BLAS and for the sketch; column-major A. Timings are the median of 3 runs after a warm-up.

---

## 0. Application and criteria (how the requirements are met)

**Application: least-squares data fitting.** Fit y = f(t) + noise at m sample points with n basis functions: A_ij = φ_j(t_i). Each physical knob controls one numerical property:

| Knob | Controls | Values |
|---|---|---|
| Basis (Chebyshev / Gaussian kernel / monomial) | conditioning κ | 8 → 5×10⁷ → 1.4×10¹¹ |
| Measurement noise | residual size ‖r‖/‖b‖ | 7.5×10⁻⁶ → 3×10⁻² |
| Sampling (uniform / clustered near 0) | coherence (max leverage) | ≈1/n → ≈1 (maximal) |
| More basis functions under clustered sampling | numerical rank deficiency | κ ≈ 3×10¹⁶ |

The five test families are in `tables/t1_problems.tex` (`problems.py: FAMILIES`).

**Criteria:**
1. Forward error, relative to what a backward-stable solver can achieve, u(κ + κ²‖r‖/(‖A‖‖x‖)).
2. Backward error (Karlson–Waldén estimate, validated against the exact formula).
3. Wall-clock time on a 2-thread machine.
4. Robustness: coherent data, rank deficiency, and the sketch parameters γ and ζ.

**Algorithms:** sketch-and-solve (SAS), iterative sketching with momentum, SPIR and CQRRPT, against Householder QR (LAPACK `dgels`) as the baseline.

**Ground truth:** for accuracy we use the *exact* solution of the stored floating-point problem. AᵀA and Aᵀb are formed exactly with integer arithmetic, then solved in multiprecision (see `VALIDATION.md` for why this matters).

**Published heuristics interrogated:**
- **H1.** "Randomized solvers win for large, highly overdetermined problems." When exactly, and why?
- **H2.** The published sketch-size and sparsity defaults: γ = 1.25 (CQRRPT), ≈2 (LSRN, Ski-LLS), 12 (SPIR), 20 (momentum); ζ = 4 vs 8.
- **H3.** "Iterative sketching is not backward stable." When does that matter?

**Recommender:** §5.

---

## 1. Accuracy and stability (E1; Fig. 1, Table 2)

**Setup:** five regression problems at m = 20,000, five sketches each.

| Problem | κ | ‖r‖/‖b‖ | SAS FE/scale | Momentum BE | SPIR BE | CQRRPT BE | QR BE |
|---|---|---|---|---|---|---|---|
| Chebyshev | 8 | 2×10⁻³ | 3×10¹² | 3×10⁻¹⁸ | 2×10⁻¹⁷ | **6×10⁻¹⁶** | 6×10⁻¹⁷ |
| Kernel, low noise | 5×10⁷ | 7.5×10⁻⁶ | 1×10⁷ | 1×10⁻¹⁷ | 8×10⁻¹⁸ | 1×10⁻¹⁷ | 2×10⁻¹⁷ |
| Kernel, high noise | 5×10⁷ | 2×10⁻² | 8×10⁶ | 2×10⁻¹⁷ | 7×10⁻¹⁸ | 2×10⁻¹⁷ | 2×10⁻¹⁷ |
| Monomial | 1.4×10¹¹ | 3×10⁻² | 5×10³ | 7×10⁻¹⁸ | 4×10⁻¹⁸ | 9×10⁻¹⁸ | 2×10⁻¹⁷ |
| Clustered (coherent) | 3×10⁶ | 2×10⁻³ | 7×10⁷ | 2×10⁻¹⁷ | 5×10⁻¹⁸ | 1×10⁻¹⁷ | 2×10⁻¹⁷ |

**Findings:**
- **SPIR, momentum, CQRRPT and QR all reach the backward-stable forward-error level on every problem** (FE/scale ≤ 1, apart from CQRRPT on Chebyshev; see the third bullet). Their residuals are optimal to within 10⁻¹³ relative.
- **SAS is 10³ to 10¹² times less accurate in x.** Its residual is only about 15% above optimal (at γ = 4). See §4 for why.
- **CQRRPT is slightly less accurate than QR on well-conditioned problems:** backward error 6×10⁻¹⁶ ≈ 5u, and forward error up to 11× the scale.
  - **Why:** CholeskyQR's orthogonality loss is about u·κ(M_pre)². With the paper's small sketch (γ = 1.25, so η ≈ 0.89), the preconditioned matrix can have κ ≈ 18.
  - **Evidence:** the error shrinks as γ grows (BE 7.4×10⁻¹⁶ → 4.8×10⁻¹⁶ → 3.9×10⁻¹⁶ for γ = 1.25 → 2 → 4).
  - **Fix:** one step of iterative refinement (2 extra passes over A) brings BE to 3×10⁻¹⁸.
- **Momentum was backward stable on every regression problem.** This contradicts the paper's warning; §2 explains why.

---

## 2. When is momentum not backward stable? (E1b; Fig. 2) — heuristic H3

**Setup:** synthetic problems with ‖A‖ = ‖x‖ = 1, κ ∈ {10⁴, 10⁷, 10¹⁰}, ‖r‖ ∈ {10⁻⁹ … 10⁻¹}.

**Finding:** momentum's backward error depends on a single number,

  **θ = κ(A)·‖r‖ / (‖A‖‖x‖)**,

and not on κ or ‖r‖ separately. Problems with equal θ give equal backward error at κ = 10⁴, 10⁷ and 10¹⁰:
- **θ ≲ 10:** u-level, about 10⁻¹⁷, the same as QR and SPIR.
- **θ > 10:** it grows like θ^0.81. Measured: 7.7×10⁻¹⁶ at θ = 10³, 4–7×10⁻¹⁵ at 10⁴, 3×10⁻¹³ at 10⁶, 4.5×10⁻¹² at 10⁷.
- **SPIR and QR** stay at about 10⁻¹⁷ for all θ.

**Interpretation:** θ is the quantity that multiplies κ² in the forward-error bound, u(κ + κ·θ). A merely forward-stable method's error has the right size but, for large θ, the wrong "direction", so it isn't the exact solution of any nearby problem.

**Why regression problems were safe:** their θ is about 10⁻² to 80. An ill-conditioned basis (monomials, wide kernels) comes with *large coefficients* ‖x‖, which keeps θ moderate. The paper's benchmark (‖x‖ = 1, κ = 10¹⁰, ‖r‖ = 10⁻³) has θ = 10⁷, an adversarial regime that data fitting rarely produces.

**Refined heuristic:** "momentum is backward stable when θ ≲ 100." θ can be estimated cheaply from the sketch (§5).

---

## 3. When do randomized solvers beat QR? (E2; Fig. 3, Table 3) — heuristic H1

**Speedup over QR** (Chebyshev regression, 2 threads):

| m \ n | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| 20,000 | SPIR 0.50, CQRRPT 0.57 | 0.82 / 0.76 | 0.64 / 1.18 | 1.03 / 1.49 |
| 50,000 | 0.24 / 0.66 | 0.76 / 1.44 | 1.16 / 1.57 | 1.27 / 1.61 |
| 100,000 | 0.47 / 0.82 | 1.14 / 1.62 | 1.44 / 2.38 | 1.50 / 2.02 |
| 200,000 | 0.96 / 1.58 | 1.57 / 3.32 | 1.68 / 2.80 | **2.08** / 1.72 |

Momentum is usually slower than SPIR (10–40% on the larger problems): with fixed parameters it runs about 30 iterations where SPIR's CG needs about 23. SAS is 2–8.5× faster than QR but inaccurate.

**The cost model explains this.** It's built from three constants measured once: one pass over A runs at BW = 20 GB/s, BLAS-3 at 45 Gflop/s, and Householder QR's rate is fitted as F_QR(n) = 19.4 Gflop/s · n/(n + 203). Dividing each method's run time by mn, the number of entries in A:

| Method | Cost per entry of A |
|---|---|
| QR | 2n / F_QR(n), which grows with n |
| SPIR | (sketch) + (2k + 4) · 8 bytes / BW, with k ≈ 23 CG iterations: **constant in n** |
| Momentum | (sketch) + 2k · 8 / BW, with k ≈ 30: constant in n |
| CQRRPT | (sketch) + 3 · 8 / BW + 2n / F₃: grows with n, but at BLAS-3 speed |

On large problems (m·n ≥ 10⁷) the model predicts measured times to within about ±25% for SPIR and momentum, within a factor of 2 for SAS and CQRRPT (it underestimates CQRRPT), and within about ±50% for QR.

**What follows from the model:**
- **SPIR and momentum overtake QR at n\* ≈ 115–130,** almost independent of m once m ≫ n. Measured: between 50 and 150, the low end at large m, where fixed overheads matter less.
- **The crossover is set by machine balance,** roughly n\* ≈ (F_QR/BW)·4(2k + 4) plus a sketch term. QR does about 2n flops per entry, while an iterative method makes about 50 memory-bound passes. More cores sharing one memory bus raise F_QR/BW, and with it n\*.
- **CQRRPT wins earliest** (measured from n ≈ 50–100 once m ≥ 50k). Like QR it does O(n) flops per entry, but at BLAS-3 speed (45 vs ≈ 8–15 Gflop/s for QR at these n).
- **SPIR's per-entry cost is flat while CQRRPT's grows,** so SPIR eventually wins: the model predicts beyond n ≈ 600, and measured SPIR already beats CQRRPT at m = 200k, n = 400 (2.08× vs 1.72× over QR).
- **The speedups are modest on 2 cores** (best 2.1× for SPIR, 3.3× for CQRRPT), consistent with the published "large and highly overdetermined" heuristic. The model makes "large" precise: **n beyond about 120 and m/n in the hundreds.**

**Known implementation cost:** applying the sparse sketch costs about 11 passes' worth of time, because of scipy's generic kernel and a layout copy. A compiled kernel would lower n\* somewhat.

---

## 4. Are the published parameter defaults right? (E3; Figs. 4–6) — heuristic H2

**Sketch size for SPIR and momentum** (time relative to QR):

| γ | 2 | 4 | 8 | 12 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|---|---|
| SPIR (200k × 200) | 1.27 | 0.90 | 0.76 | 0.71 | 0.66 | **0.56** | 0.67 | 0.70 |
| Momentum (200k × 200) | 2.05 | 1.15 | 1.00 | 0.95 | 0.77 | **0.76** | 0.81 | 0.81 |
| SPIR (200k × 400) | 1.48 | 0.78 | 0.60 | 0.55 | 0.51 | **0.49** | 0.51 | 0.76 |

**Findings:**
- **The optimum is wide and flat:** γ ≈ 8–80 is within about 25% of the best, and the best is near γ ≈ 40.
- **The published defaults (12 for SPIR, 20 for momentum) are near-optimal.** They sit within 1–27% of the best.
- **Small sketches (γ ≈ 2, the LSRN / Ski-LLS choice) are 2.3–3× slower than optimal here.**

**Why the optimum is flat:** the iteration count is k ≈ ln(1/u)/ln(1/η) with η = γ^{-1/2}. That is, **k ∝ 1/ln γ**. Measured SPIR iterations: 68, 39, 23, 15, 11 at γ = 2, 4, 12, 40, 160 (Fig. 5). Meanwhile, the cost of factoring the sketch grows *linearly*, 2γn³. Halving the iteration count needs γ *squared*, so the minimum is shallow.
- **Where it lies (model):** the balance point γ ln²γ ∝ (m/n²)·(F/BW) puts the model's optimum at γ ≈ 34–85, flat within 10% from about 14 to 200. That agrees with the measurements.
- **When small γ makes sense:** only when factoring the sketch dominates the cost, i.e. when m/n² is small. None of our problems is in that regime (m/n² between 1.25 and 5).

**CQRRPT's sketch size** (γ from 1.1 to 8): time is essentially flat (about 0.5 of QR's at 200k × 200). The default γ = 1.25 is fine for speed. For accuracy, a larger γ (or one refinement step) helps; see §1.

**SAS: accuracy against cost** (200k × 200, Fig. 6). The residual excess matches the Gaussian formula √(1 + n/(d−n−1)) − 1 at every γ:

| γ | 1.5 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Excess, measured | 0.76 | 0.43 | 0.15 | 0.067 | 0.033 | 0.015 | 0.0074 |
| Excess, predicted | 0.74 | 0.42 | 0.16 | 0.069 | 0.033 | 0.016 | 0.0076 |
| Speedup over QR | 8× | 9× | 9× | 7× | 5× | 5× | 5× |

The accuracy improves only like 1/γ, so SAS is the right tool only when a residual within a few percent is good enough.

**Sparsity ζ:**
- **Time cost:** ζ = 1 → 8 raises SPIR's time from 0.99 to 1.17 s (+18%), with unchanged iteration counts on uniform data.
- **What it buys is robustness** (§5): ζ ≥ 4 for SPIR and CQRRPT, and ζ = 8 for momentum.

---

## 5. Robustness (E4; Tables 4–5)

**Coherent data** (clustered samples, Chebyshev n = 20; κ = 2.7×10⁶; maximal leverage ≈ 1). Success rate (forward error within 10× the conditioning scale) over 10 sketches:

| ζ | SAS | Momentum | SPIR | CQRRPT |
|---|---|---|---|---|
| 1 | 0% | 80% | **100%** | 90% (rank 19 instead of 20 once) |
| 2 | 0% | 100% | **100%** | 100% |
| 4 | 0% | 90% | **100%** | 100% |
| 8 | 0% | 100% | **100%** | 100% |

**Why they differ:** a sketch that misses some high-leverage rows leaves a few badly scaled directions in AR⁻¹.
- **SPIR** uses CG, a Krylov method, which adapts to the actual spectrum and absorbs a few outlying eigenvalues with a few extra iterations.
- **Momentum's** fixed step size and momentum assume every eigenvalue lies in [(1+η)⁻², (1−η)⁻²]. An outlier breaks that assumption, and the iteration diverges.
- **CQRRPT** reads the rank straight off the sketch, so a lost direction becomes a wrong rank.

**Numerically rank-deficient fit** (clustered samples, n = 50; κ ≈ 3×10¹⁶; SVD numerical rank 44). Measured against the truncated-SVD (minimum-norm) solution:

| Method | Residual vs. optimum | ‖x‖ / ‖x_minnorm‖ |
|---|---|---|
| SVD | 0 | 1 |
| QR | −1.2×10⁻⁴ | 2.7×10⁵ |
| Momentum | −6.4×10⁻⁵ | 6.4×10⁵ |
| CQRRPT | −9.9×10⁻⁵ | **3.6×10³** (reports rank 47) |
| SPIR | **+3.3×10²** (fails) | 5.9×10⁹ |
| SAS | +0.11 | 1.7×10⁶ |

A negative residual difference means the method fit noise directions (σ ≈ u) with huge coefficients. SPIR fails outright: its κu ≪ 1 assumption is violated. CQRRPT is the only randomized method that flags the problem by reporting the rank, and the only one with a contained solution norm. The gap between its rank (47) and the SVD's (44) is a tolerance choice.

---

## 6. The recommender (E5; Table 6)

**Recommender (`recommender.py: solve`).** It decides before solving, using only the cost model and, when needed, one sketch that the chosen solver then reuses:
1. **Rank the methods** by predicted time for this (m, n): QR, CQRRPT + 1 refinement step, SPIR, momentum.
2. **Residual-only target:** if the sketch is predicted cheaper than QR, sketch once. If the predicted SAS excess at γ = 12 (≈ 4.6%) is within the tolerance τ, return the SAS answer, which is already computed.
3. **If SPIR or momentum is fastest,** sketch once (the solver reuses it) and estimate κ̂ = κ(R) and θ̂ = κ̂·ρ/(‖R‖‖x₀‖):
   - **κ̂ > 1/(30u):** switch to CQRRPT, since the problem is rank-deficient.
   - **Backward stability required and θ̂ > 100:** switch from momentum to SPIR.
4. **CQRRPT** handles rank itself.

**Evaluation:** 13 regression problems (5 families, m from 20k to 200k, n from 16 to 200) × 3 targets (residual within 10%, forward stable, backward stable) = 39 cases. The oracle runs all six method variants and takes the fastest that meets the target. The recommender's time includes its own decision and sketch.

**Results** (`tables/t6_recommender.tex`):

| Strategy | Targets met | Time vs. oracle (geometric mean) | Worst |
|---|---|---|---|
| **Recommender** | **39 / 39** | **1.04×** (median 1.01×) | 2.76× |
| Always QR | 39 / 39 | 1.90× | — |
| Always SPIR | 39 / 39 | 2.86× | — |

- **By target:** residual-only 1.02× (QR: 2.32×), forward 1.07×, backward 1.04× (QR: 1.72× for both).
- **Large problems only** (m ≥ 100k, n ≥ 100): 0.95×, against 3.50× for always-QR. The recommender can beat the oracle slightly because its single sketch is reused.
- **Choices made:** QR 16, CQRRPT + refinement 12, SAS 11.
- **Its misses are all at the smallest sizes,** where run times are a few milliseconds and the cost model's fixed-overhead term is crude. On two tiny residual-target problems (20k × 20 and 200k × 20) it picked SAS while QR was about 2.5× faster.

**At n ≤ 200 the cost model never routes to SPIR or momentum,** because CQRRPT's BLAS-3 speed wins there. A larger check at m = 100,000, n = 800:
- **The model's predicted SPIR / CQRRPT crossover holds:** SPIR 3.52 s and CQRRPT + refinement 3.56 s are tied, momentum takes 4.49 s, and QR 5.2 s.
- **The recommender chose CQRRPT + refinement** (3.38 s end to end, accurate to 10⁻¹⁵ relative to QR).
- **A rank-deficient clustered version** of the same size was routed to CQRRPT, which reported rank 472 of 800.
- **The κ̂ / θ̂ checks** (rank deficiency, momentum's backward stability) only become active for n beyond about 1000 on this machine, past what we could time here. Their basis is the E1b and E4 results.

---

## 7. Answers to the heuristics, in one place

- **H1 ("randomized wins for large, overdetermined problems"):**
  - *True, and quantifiable:* SPIR and momentum overtake QR once n ≳ 120 (when m/n is large), because their cost per entry of A is constant while QR's grows like n/F_QR(n). The crossover is set by machine balance (flop rate vs. memory bandwidth).
  - *Refinement:* CQRRPT, a randomized *direct* method, wins earlier (from n ≈ 100) through BLAS-3 efficiency, but is overtaken by SPIR at large n (≈ 400–600).
- **H2 (defaults):**
  - SPIR's and momentum's defaults (γ = 12, 20) are near-optimal, because the optimum is flat (k ∝ 1/ln γ). γ ≈ 2 is 2–3× too slow for m/n² ≳ 1.
  - CQRRPT's γ = 1.25 is fine for speed but costs accuracy (about 5u). One refinement step fixes it.
  - ζ = 8 costs about 18% over ζ = 1 and buys robustness on coherent data, which momentum needs.
- **H3 ("iterative sketching is not backward stable"):**
  - *True only when θ = κ‖r‖/(‖A‖‖x‖) ≳ 100.* Its backward error grows like θ^0.8. Regression problems had θ ≤ 80.
- **Robustness:**
  - SPIR is the most robust to poor sketches but fails on rank-deficient problems.
  - CQRRPT is the only method that detects rank deficiency.
  - Momentum is fast and simple but fragile with sparse sketches on coherent data.
