# `adaptive_lstsq`: decision flowchart

`adaptive_lstsq(A, b)` in [adaptive.py](adaptive.py) works like MATLAB's `A \ b` for tall
least squares. It inspects the problem, routes it to one of the solvers in
[randls.py](randls.py), and then checks the answer before returning it. Every call records
the nodes it visited in `info["path"]`; pass `verbose=True` to print them.

```mermaid
flowchart TD
    S(["A, B"]) --> I["inspect: m, n, k = number of RHS,<br/>sparse?, nnz"]
    I --> N1{"N1: tall and large?<br/>m ≥ 4n and m·n² > 1e6"}
    N1 -- "no" --> QRCP1["QRCP · LAPACK gelsy<br/>rank-revealing"]
    N1 -- "yes" --> N2{"N2: min_norm?"}
    N2 -- "yes" --> SVD["SVD · LAPACK gelsd<br/>minimum-norm"]
    N2 -- "no" --> N3{"N3: tol ≥ 1e-2 and<br/>(1 + 1/tol)·n ≤ m/4?"}
    N3 -- "yes" --> SAS["sketch-and-solve<br/>d = (1 + 1/tol)·n"]
    N3 -- "no" --> N4{"N4: cost model<br/>(calibrated per machine)<br/>+ memory guard"}
    N4 -- "QR cheapest" --> QR["Householder QR · dgels"]
    N4 -- "CQRRPT cheapest" --> CQ["CQRRPT-LS, ζ = 8"]
    N4 -- "SPIR cheapest" --> N5{"N5: probe sketch [SA SB], γ from model<br/>rcond(R) ≤ max(d, n)·eps?"}
    N5 -- "yes: rank-deficient / κu ≈ 1" --> CQ
    N5 -- "no" --> SPIR["SPIR, ζ = 8<br/>reuses probe sketch"]
    N6{"N6: certificate<br/>‖Aᵀr‖ / (‖A‖(‖A‖‖x‖ + ‖r‖)) ≤ 100u?"}
    QRCP1 --> N6
    QR --> N6
    CQ --> N6
    SPIR --> N6
    SVD --> N6
    N6 -- "yes" --> OUT(["x, info"])
    N6 -- "no" --> FB["re-solve with QRCP"]
    FB --> OUT
    SAS --> OUT
```

## What each node decides, and the evidence for it

| Node | Test | Exit | Why |
|---|---|---|---|
| N1 | `m < 4n` or `m n² ≤ 1e6` | QRCP (gelsy) | When A is not tall, a sketch is not much smaller than A. On tiny problems, fixed overheads dominate. MATLAB also uses column-pivoted QR for rectangular `A`. |
| N2 | `min_norm=True` | SVD (gelsd) | CQRRPT and QRCP return a *basic* solution when A is rank-deficient. SVD returns the minimum-norm one. |
| N3 | `tol ≥ 1e-2` and the sketch fits | sketch-and-solve, `d = (1+1/tol) n` | Gaussian theory gives `E[‖r‖/‖r*‖ − 1] ≈ n / (2(d−n))`, so a sketch of this size keeps the residual within `(1+tol)` of optimal. Sketch-and-solve still has a large forward error (`tol` only constrains the residual). |
| N4 | predicted time; for SPIR, also the best γ ∈ {2, 3, 4, 6, 8, 12, 16} | QR / CQRRPT-LS / SPIR | Flop and byte counts × kernel rates measured on this machine at several sizes (`machine_profile()`, cached in `.adaptive_profile.json`). It picked the measured winner in 23 of 24 dense/sparse × k ∈ {1, 10, 50} configurations; the one miss was a near-tie (277 vs 235 ms). CQRRPT-LS and QR need a dense m × n copy, so they are dropped when that copy exceeds 25% of RAM. |
| N5 | 1-norm `rcond` of the probe's R ≤ `max(d,n)·eps` | CQRRPT-LS | SPIR assumes full column rank and κu ≪ 1. CQRRPT reveals the rank and warns, as MATLAB does with "Rank deficient, rank = k". |
| N6 | backward-stability certificate ρ ≤ 100u | keep, or re-solve with QRCP | For any backward stable x, ρ ≤ ~u. Measured: stable solvers ≤ 3e-16 on every test problem; failures ≥ 1e-13 (coherent A with ζ=1: 2e-7; momentum on κ=1e10: 1.6e-13). |

## Why some solvers are never chosen automatically

* **Iterative sketching with momentum.** Each step costs the same as an SPIR step (two
  passes over A). It needs as many or more steps, it is only *forward* stable (backward
  error ~1e-12 on hard problems), and it diverges when the sketch is poor (see
  `results/coherent.png`). It remains available as `method="momentum"`.
* **ζ < 8.** With 1 or 2 nonzeros per sketch column, the sketch loses directions of coherent
  matrices. Every randomized path therefore uses ζ = 8. On dense A this costs CQRRPT about
  10–20% compared with ζ = 4.

## Which solver wins where (Apple M4 Max, 14 threads, Accelerate BLAS)

* **Dense, tall:** CQRRPT-LS wins at n ≥ ~100, by 1.5–7× over SPIR, and its lead grows with
  k. For n ≲ 50, LAPACK QR is as fast. Here dense BLAS-3 is so fast that SPIR does not win
  dense problems, at least up to n = 1000.
* **Sparse:** SPIR with a small sketch (γ = 3, so d = 3n) wins at 0.1–5% density. CQRRPT-LS
  must densify A (8mn bytes) and pay m n² dense work. With many right-hand sides and higher
  density, CQRRPT-LS takes over again, and the cost model switches with it.
* **Rank-deficient or numerically singular:** CQRRPT-LS (rank-revealing), or SVD if
  `min_norm=True`.

## Reproduce

```bash
python benchmarks.py branches     # one input per exit above: node reached + accuracy
python benchmarks.py suite        # mixed suite: adaptive pick vs fastest accurate solver
python -m pytest -q test_adaptive.py
```
