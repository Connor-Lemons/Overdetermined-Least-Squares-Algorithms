```mermaid
flowchart TD
    START(["Input: A (m × n), B (m × k),<br/>accuracy tol, stability mode (backward vs. forward)"])

    START --> N1{"N1 [Shape & Width]<br/>Tall & wide enough?<br/>m/n ≥ ????  AND  n ≥ ????"}
    N1 -- "No (not tall or too skinny)" --> L1["Leaf 1: Hypothesis = Householder QR<br/>(2mn² beats sketch overhead)<br/>Empirical winner: ????"]

    N1 -- "Yes" --> N2{"N2 [Tolerance]<br/>Rough residual OK?<br/>tol ≥ ????  AND  (1 + 1/tol)·n ≤ m / ????"}
    N2 -- "Yes" --> L2["Leaf 2: Hypothesis = SAS<br/>d = ⌈(1 + 1/tol)·n⌉,  ζ = ????<br/>Empirical winner: ????"]

    N2 -- "No (need machine precision)" --> S0["Step 0 [Shared Coherence-Safe Sketch & Diagnostics]<br/>• Draw sparse sign S with ζ = ???? (guards against coherent A)<br/>• Compute Y = SA, C = SB; factor Y = QR<br/>• Fact 1 check: κ̂ = κ(R) ≈ κ(SA) ≈ κ(A)<br/>• Warm-start X₀ = R⁻¹QᵀC ⇒ ‖r̂‖/‖B‖ ≈ ‖r*‖/‖B‖"]

    S0 --> N3{"N3 [Rank vs. Conditioning]<br/>Numerically rank-deficient?<br/>κ̂ · u ≥ ????"}
    N3 -- "Yes (rank-deficient)" --> L3["Leaf 3: Hypothesis = CQRRPT-LS (ζ = ????)<br/>(pivoted sketch reveals rank)<br/>Empirical winner: ????"]

    N3 -- "No (full rank: κ̂·u ≪ 1)" --> N4{"N4 [Sparsity & #RHS k]<br/>Dense (density ≥ ????)<br/>OR  density · k ≥ ???? ?"}
    N4 -- "Yes (BLAS-3 amortizes)" --> L4["Leaf 4: Dense / Multi-RHS<br/>Flop hypothesis: SPIR / IS-Mom<br/>BLAS-3 hypothesis: CQRRPT-LS<br/>Empirical winner: ????"]

    N4 -- "No (sparse & moderate k)" --> N5{"N5 [Stability + Hardness: κ̂, ‖r*‖, ‖B‖]<br/>Need backward stability<br/>OR  κ̂ · (‖r̂‖ / ‖B‖) ≥ ???? ?"}
    N5 -- "Yes (backward-stable or hard/inconsistent)" --> L5["Leaf 5: Hypothesis = SPIR<br/>(sparse d = ????·n, ζ = ????)<br/>Empirical winner: ????"]
    N5 -- "No (forward stability OK; well-cond. or small ‖r*‖/‖B‖)" --> L6["Leaf 6: Easy Sparse<br/>Theory hypothesis: IS-Momentum (no dot products)<br/>vs. SPIR (smaller d, adaptive CG)<br/>Empirical winner: ????"]

    L1 --> N6{"N6 [Cheap Backward-Error Certificate]<br/>ρ = ‖AᵀR‖ / (‖A‖(‖A‖‖X‖ + ‖R‖)) ≤ ???? · u ?"}
    L3 --> N6
    L4 --> N6
    L5 --> N6
    L6 --> N6

    N6 -- "Pass" --> OUT(["Return X, info"])
    N6 -- "Fail (adversarial coherence / bad sketch)" --> FB["Fallback: ????<br/>(CQRRPT-LS or Householder QR)"] --> OUT
    L2 --> OUT
```