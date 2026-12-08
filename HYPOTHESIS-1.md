```mermaid
flowchart TD
    START(["Input: A (m × n), B (m × k),<br/>accuracy tol, stability mode (backward vs. forward)"])

    START --> N1{"N1 [Shape & Width]<br/>Tall & wide enough?<br/>m/n ≥ 4  AND  n ≥ 80"}
    N1 -- "No (not tall or too skinny)" --> QR["Householder QR<br/>(baseline; O(2mn²) beats sketch overhead)"]

    N1 -- "Yes" --> N2{"N2 [Tolerance]<br/>Rough residual OK?<br/>tol ≥ 10⁻²  AND  (1 + 1/tol)·n ≤ m/4"}
    N2 -- "Yes" --> SAS["Sketch-and-Solve (SAS)<br/>d = ⌈(1 + 1/tol)·n⌉,  ζ = 8<br/>(1 pass; residual within 1 + tol)"]

    N2 -- "No (need machine precision)" --> S0["Step 0 [Shared Coherence-Safe Sketch & Diagnostics]<br/>• Draw sparse sign S with ζ = 8 (protects against coherent A)<br/>• Compute Y = SA, C = SB; factor Y = QR<br/>• Fact 1: κ̂ = κ(R) ≈ κ(SA) ≈ κ(A)<br/>• Warm-start X₀ = R⁻¹QᵀC ⇒ ‖r̂‖/‖B‖ ≈ ‖r*‖/‖B‖"]

    S0 --> N3{"N3 [Rank vs. Conditioning]<br/>Numerically rank-deficient?<br/>κ̂ · u ≥ 10⁻²  (i.e. κ̂ ≳ 10¹⁴)"}
    N3 -- "Yes (rank-deficient)" --> CQ1["CQRRPT-LS (ζ = 8)<br/>(pivoted sketch reveals rank k < n;<br/>returns basic solution)"]

    N3 -- "No (full rank: κ̂·u ≪ 1)" --> N4{"N4 [Sparsity & #RHS k]<br/>Dense (density ≥ 10%)<br/>OR  density · k ≥ 1.0?"}
    N4 -- "Yes (BLAS-3 amortizes)" --> CQ2["CQRRPT-LS (ζ = 8)<br/>(3mn² pure BLAS-3; 1/k amortization across B)"]

    N4 -- "No (sparse & moderate k)" --> N5{"N5 [Stability + Hardness: κ̂, ‖r*‖, ‖B‖]<br/>Need backward stability<br/>OR  κ̂ · (‖r̂‖ / ‖B‖) ≥ 10²?"}
    N5 -- "Yes (backward-stable or hard/inconsistent)" --> SPIR["SPIR (d = 3n sparse, ζ = 8)<br/>(reuses R & X₀; adaptive CG + 2× refinement<br/>⇒ backward stable even on coherent/hard A)"]
    N5 -- "No (forward stability suffices, well-cond. or small ‖r*‖/‖B‖)" --> MOM["IS-Momentum (d = 20n, ζ = 8)<br/>(forward stable, zero inner products;<br/>note: on single-node CPU, SPIR d=3n matches/beats it)"]

    QR --> N6{"N6 [Cheap Backward-Error Certificate]<br/>‖AᵀR‖ / (‖A‖(‖A‖‖X‖ + ‖R‖)) ≤ 100u?"}
    CQ1 --> N6
    CQ2 --> N6
    SPIR --> N6
    MOM --> N6

    N6 -- "Pass" --> OUT(["Return X, info"])
    N6 -- "Fail (adversarial coherence / bad sketch)" --> FB["Fallback: CQRRPT-LS (dense/rank) or Householder QR"] --> OUT
    SAS --> OUT
```