We want to take a clean, hypothesis-driven approach to our 18.335 flowchart using ONLY five solvers:
1. Householder QR (baseline: scipy dgels with proper workspace)
2. SAS (Sketch-and-Solve)
3. IS-Momentum (Iterative Sketching with Momentum)
4. SPIR (Sketch-and-Precondition with Iterative Refinement)
5. CQRRPT-LS (CQRRPT + our Alg. 8 least-squares solve)

Do NOT include SVD, QRCP, machine_profile(), or complex fallback logic in this experiment script.
Write a standalone script `flowchart_discovery.py` (reusing the solvers in `randls.py`) that empirically determines every `????` threshold and tests ALL FIVE solvers at every leaf of our hypothesis flowchart:

- Pin BLAS threads explicitly (support `--threads 1` and `--threads all`; print exact thread count and hardware info at the top).
- For every test case, run ALL 5 solvers and record:
  * median wall-clock time (ms)
  * forward error (FE)
  * residual suboptimality (RS)
  * backward error (BE)
  * cheap optimality certificate rho = ||A^T R||_F / (||A||_F * (||A||_F * ||X||_F + ||R||_F))
  * backward-stable pass (BE <= 1e-13 and finite and ||X|| not blown up)
  * forward-stable pass (FE <= 10 * QR_FE and finite)

Run these 7 targeted discovery experiments matching Nodes N1-N6 and Step 0:

1. **N1 Threshold & Leaf 1 (Shape m/n and absolute width n — Randomized vs. Householder QR):**
   - Sweep dense full-rank grids over m/n in [2, 4, 10, 50, 500] and n in [20, 50, 80, 100, 200, 500] (keeping m <= 200,000).
   - Output a 2D winner grid showing the fastest backward-stable solver at each (m/n, n) cell so we can read off the exact `m/n >= ????` and `n >= ????` crossover where randomized solvers beat Householder QR.

2. **N2 Threshold & Leaf 2 (Tolerance for SAS):**
   - On a tall dense matrix (100,000 x 200, kappa=1e4, ||r*||/||b||=0.1), sweep residual tolerance `tol` in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001], setting SAS sketch size d = ceil((1 + 1/tol) * n).
   - Compare SAS runtime, RS, and FE against the fastest exact solver to determine the exact `tol >= ????` and sketch-ratio `(1 + 1/tol)*n <= m / ????` cutoff where SAS stops being faster than exact randomized solvers.

3. **Step 0 Diagnostics & Sketch Sparsity ζ (Coherence + Fact 1 Verification):**
   - (a) Coherence stress test: On coherent vs. incoherent 50,000 x 100 matrices, sweep zeta in [1, 2, 4, 8] across SAS, IS-Momentum, SPIR, and CQRRPT-LS to determine the minimum safe `zeta = ????`.
   - (b) Diagnostic accuracy check: Across kappa in [1e1, 1e4, 1e8, 1e12] and ||r*||/||b|| in [1e-8, 1e-3, 0.5], verify how accurately Step 0's cheap estimates `kappa_hat = cond(R)` and `r_hat / ||B||` (from SAS warm-start X0) track the true `kappa(A)` and `||r*|| / ||B||`.

4. **N3 Threshold & Leaf 3 (Rank-Deficient vs. Ill-Conditioned Full-Rank Boundary):**
   - Sweep kappa in [1e8, 1e10, 1e12, 1e13, 1e14, 1e15, 1e16] PLUS true rank-deficient matrices (50,000 x 200, true rank 150, both dense and 1% sparse).
   - Test all 5 solvers and report RS, ||x||, BE, rho, and time to find:
     (a) the exact `kappa_hat * u >= ????` threshold where full-rank solvers (SPIR, IS-Momentum, QR) break down and CQRRPT-LS is required, and
     (b) the empirical winner at Leaf 3.

5. **N4 Threshold & Leaf 4 (Sparsity density & #RHS k — CQRRPT-LS vs. SPIR vs. IS-Momentum vs. QR):**
   - On a 100,000 x 300 full-rank matrix, sweep density in [0.1%, 0.5%, 1%, 2%, 5%, 10%, 25%, 100% (dense)] and number of right-hand sides k in [1, 5, 10, 25, 50].
   - Include SPIR with gamma in [3, 6, 12] so we also measure the optimal sparse `gamma = ????`.
   - Output a 2D winner grid over (density, k) and fit the empirical boundary `density >= ????` OR `density * k >= ????` separating CQRRPT-LS (Leaf 4) from sparse iterative solvers (N5).

6. **N5 Threshold & Leaves 5–6 (Stability Mode, κ, and ||r*||/||B|| — Does IS-Momentum EVER beat SPIR?):**
   - On both sparse (100,000 x 300, 1% nnz) and dense (100,000 x 200) matrices, sweep kappa in [1e1, 1e4, 1e8, 1e10] and ||r*||/||b|| in [1e-10, 1e-6, 1e-3, 0.5] (compute the product `kappa * (||r*|| / ||b||)` for each cell).
   - Test all 5 solvers for both single-RHS (k=1) and batched multi-RHS (k=10, 50 if supported).
   - Report:
     (a) the exact `kappa_hat * (||r_hat|| / ||B||) >= ????` boundary where IS-Momentum loses backward stability,
     (b) the fastest backward-stable winner at Leaf 5, and
     (c) whether IS-Momentum is EVER faster than SPIR/CQRRPT-LS at Leaf 6 when only forward stability is required (so we can decide whether N5 / Leaf 6 survives or gets pruned in our final flowchart).

7. **N6 Threshold (Backward-Error Certificate Cutoff `rho <= ???? * u`):**
   - Aggregate `rho / u` across ALL passing runs vs. ALL failing runs from Experiments 1-6 (including the coherent zeta=1 failures and ill-conditioned momentum failures).
   - Report `max(rho / u)` over all backward-stable passes and `min(rho / u)` over all backward-stability failures to determine the cleanest cutoff `rho <= ???? * u` (and flag any rank-deficient blow-up where small `rho` hid a huge `||x||`, confirming why N3 must run before N6).

At the end of the script, print a clean "FILL-IN-THE-BLANKS SUMMARY" that:
- Prints the exact measured value for every `????` in N1, N2, Step 0, N3, N4, N5, and N6.
- Prints a table for Leaves L1-L6 comparing: Hypothesis vs. Fastest Backward-Stable Winner vs. Fastest Forward-Stable Winner.
- Flags every leaf where the empirical winner contradicts the naive asymptotic flop prediction (or where a branch can be pruned).
Save all raw tables to `results/flowchart_discovery/` as CSVs so we can plot 2D phase diagrams/heatmaps for our Beamer slides.