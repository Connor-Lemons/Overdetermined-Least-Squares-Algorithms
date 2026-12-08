# Real-data hypotheses for `meta_lstsq`

Workflow per dataset:

1. Fetch the data: `python real_data.py fetch NAME`
2. Read its card: `python real_data.py card NAME`. The card shows m, n, m/n, k, storage,
   density, column scales and all-zero columns. It does **not** show the route.
3. Write the prediction in the table below **before** running.
4. Run it: `python real_data.py run NAME`. The output shows the route `meta_lstsq` took under
   the Run 1 and Run 2 thresholds, the route `adaptive_lstsq` took, and how each solver did.

## Rules to predict with

| Node | Run 1 (full sweep, default) | Run 2 (timing repeat) | What to look at on the card |
|---|---|---|---|
| N1 | randomized iff m/n ≥ 50 and n ≥ 50 | m/n ≥ 10 and n ≥ 80 | m/n, n |
| N2 | SAS iff `--tol` ≥ 0.01 and (1+1/tol)·n ≤ m/9.8 | same | only with `--tol` |
| N3 | CQRRPT-LS iff κ̂·u ≥ 0.041 (κ̂ ≈ κ(A) from the sketch) | same | all-zero or duplicate columns, column-norm ratio (raw features with very different units), one-hot blocks plus an intercept |
| N4 | CQRRPT-LS iff density ≥ 1 or density·k ≥ 0.5 | density·k ≥ 1 | storage (a dense ndarray counts as density 1), density, k |
| N5 | backward mode: SPIR | same | `--stability forward` makes N5 look at κ̂·r̂ |
| N6 | keep if ρ ≤ 64.9u, else QR | same | large ‖r*‖/‖B‖ together with large κ |

Features that are linear combinations of others make A rank-deficient. Examples: an intercept
plus one-hot indicators that sum to 1, or constant columns. Then κ̂·u ≈ 1, and plain QR / SPIR
can return a blown-up x.

## Predictions

| Dataset | m × n (with intercept), k | Predicted leaf / solver (Run 1) | Run 2 differs? | Why | Result | Correct? |
|---|---|---|---|---|---|---|
| well1850 | | | | | | |
| illc1850 | | | | | | |
| superconduct | | | | | | |
| onlinenews | | | | | | |
| ctslices | | | | | | |
| mnist | | | | | | |
| covtype | | | | | | |
| landmark | | | | | | |
| yearmsd | | | | | | |
| susy (large) | | | | | | |

Variations worth predicting separately:
- `--k 1`: one right-hand side. This changes density·k at N4 (mnist, covtype).
- `--scale std`: standardized columns. This changes κ, and so possibly N3.
- `--tol 0.1`: a rough residual is acceptable (N2 → SAS).
- `--stability forward`: N5 is tested.

## Synthetic held-out problems (`validate_meta.py`)

These 18 problems were not used to fit the thresholds. ρ = ‖r*‖/‖b‖ is the relative size of
the optimal residual. κ is the condition number of the nonzero part of the spectrum. Sparse
problems are stored as scipy.sparse CSR. There is no intercept column. `--quick` multiplies
every m by 0.2, which changes m/n and so N1: predict for the full sizes below.

| # | Problem | m × n | m/n | κ | ρ | k | density | rank | tol | stability | Predicted leaf (Run 1) | Run 2 differs? | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | short dense | 3000 × 500 | 6 | 1e5 | 1e-4 | 1 | dense | full | – | backward | | | |
| 2 | skinny dense | 150000 × 30 | 5000 | 1e3 | 1e-2 | 1 | dense | full | – | backward | | | |
| 3 | mid dense | 20000 × 100 | 200 | 1e7 | 1e-5 | 1 | dense | full | – | backward | | | |
| 4 | tall dense | 150000 × 250 | 600 | 1e6 | 1e-4 | 1 | dense | full | – | backward | | | |
| 5 | tall dense, tol 0.5 | 150000 × 250 | 600 | 1e6 | 1e-1 | 1 | dense | full | 0.5 | backward | | | |
| 6 | tall dense, tol 0.1 | 150000 × 250 | 600 | 1e6 | 1e-1 | 1 | dense | full | 0.1 | backward | | | |
| 7 | tall dense, tol 1e-3 | 150000 × 250 | 600 | 1e6 | 1e-1 | 1 | dense | full | 1e-3 | backward | | | |
| 8 | dense, many RHS | 60000 × 300 | 200 | 1e9 | 1e-7 | 20 | dense | full | – | backward | | | |
| 9 | dense, κ 1e11 | 80000 × 250 | 320 | 1e11 | 1e-9 | 1 | dense | full | – | backward | | | |
| 10 | dense, rank 200 | 80000 × 250 | 320 | 1e4 | 1e-3 | 1 | dense | 200 | – | backward | | | |
| 11 | dense, κ 1e15 | 80000 × 250 | 320 | 1e15 | 1e-10 | 1 | dense | full | – | backward | | | |
| 12 | sparse 0.5% | 150000 × 250 | 600 | 1e5 | 1e-4 | 1 | 0.005 | full | – | backward | | | |
| 13 | sparse 0.5%, forward | 150000 × 250 | 600 | 1e2 | 1e-8 | 1 | 0.005 | full | – | forward | | | |
| 14 | sparse 0.5%, forward hard | 150000 × 250 | 600 | 1e9 | 0.3 | 1 | 0.005 | full | – | forward | | | |
| 15 | sparse 0.3%, k = 4 | 200000 × 400 | 500 | 1e6 | 1e-3 | 4 | 0.003 | full | – | backward | | | |
| 16 | sparse 2%, k = 30 | 120000 × 400 | 300 | 1e4 | 1e-3 | 30 | 0.02 | full | – | backward | | | |
| 17 | sparse 8% | 100000 × 250 | 400 | 1e3 | 1e-2 | 1 | 0.08 | full | – | backward | | | |
| 18 | sparse 1%, rank 220 | 100000 × 250 | 400 | 1e3 | 1e-3 | 1 | 0.01 | 220 | – | backward | | | |

The output also gives, for each problem, the time of `meta_lstsq` relative to the fastest
accurate fixed solver ("meta/best"). That ratio is worth predicting too.
