"""
costmodel.py -- predict run times from three machine constants measured once (E2):
    BW   bytes/s for one streaming pass over A (matrix-vector product)
    F3   flop/s of BLAS-3 (dsyrk)
    Rs   flop/s of applying the sparse sketch
and the operation counts of each algorithm.  Householder QR's flop rate depends on n
(blocked QR spends a fraction of its time in BLAS-2 panel work), so it is modelled as
F_QR(n) = F_max * n / (n + n_half), the classic Hockney form, with (F_max, n_half)
fitted to the QR timings.

The sketch cost (build S + apply S) is calibrated from the solvers' own timing breakdowns
(calibrate_sketch), because it includes construction and threading overheads that a
kernel microbenchmark misses.

Times per entry of A (divide by m*n):
    QR        2n / F_QR(n)
    SPIR      2*zeta/Rs + (2k + 4) * 8/BW          [k CG its, 2 passes each; 2 refinement residuals]
    Momentum  2*zeta/Rs + 2k * 8/BW                [k iterations, 2 passes each]
    CQRRPT    2*zeta/Rs + 3 * 8/BW + 2n/F3         [gather/copy passes; trsm + syrk ~ 2 m n^2 flops]
    SAS       2*zeta/Rs
plus the small n^3 terms (QR of the d x n sketch, 2 d n^2 flops at rate F3/4).
k from theory: k ~ ln(1/u) / ln(1/eta), eta = sqrt(n/d).
"""
import numpy as np

U = 2.0 ** -53


def k_theory(gamma, method):
    eta = 1 / np.sqrt(gamma)
    k = np.log(1 / U) / np.log(1 / eta)
    return np.ceil(k) + 5 if method == "Momentum" else k


def fit_qr_rate(runs):
    """Fit F_QR(n) = Fmax n/(n + nh) to measured QR times (least squares on 1/rate)."""
    n = np.array([r["n"] for r in runs], float)
    rate = np.array([2 * r["m"] * r["n"] ** 2 / r["QR"]["t"] for r in runs])
    # 1/rate = (1/Fmax) + (nh/Fmax)(1/n)  -> linear in 1/n
    X = np.column_stack([np.ones_like(n), 1 / n])
    c, *_ = np.linalg.lstsq(X, 1 / rate, rcond=None)
    Fmax = 1 / c[0]
    return Fmax, c[1] * Fmax


def calibrate_sketch(runs, zeta_sweep):
    """Sketch cost as measured inside the solvers.
    apply S:  (c0 + a*zeta) * m*n   -- c0 = layout copy + kernel overhead, a = per nonzero touch;
              (c0, a) from the E3 zeta sweep (m=200k, n=200), rescaled by m*n.
    build S:  b * zeta * m          -- from the E2 breakdowns (m*n >= 1e7)."""
    z = np.array([r["zeta"] for r in zeta_sweep], float)
    t = np.array([r["timings"]["apply_S"] for r in zeta_sweep]) / (200_000 * 200)
    a, c0 = np.polyfit(z, t, 1)
    big = [r for r in runs if r["m"] * r["n"] >= 1e7]
    b = np.median([r["SPIR"]["timings"]["build_S"] / (8 * r["m"]) for r in big])
    return float(a), float(b), float(c0)


def predict(m, n, method, mc, qr_fit, gamma=None, zeta=None, iters=None, sk=None):
    BW, F3 = mc["bw_pass"], mc["f3_syrk"]
    a_s, b_s, c_s = sk if sk is not None else (2 / mc["sketch_rate"], 0.0, 0.0)
    P = 8 * m * n / BW                       # one pass over A
    if method == "QR":
        Fmax, nh = qr_fit
        return 2 * m * n ** 2 / (Fmax * n / (n + nh))
    defaults = {"SPIR": (12, 8), "Momentum": (20, 8), "CQRRPT": (1.25, 4), "SAS": (4, 4)}
    g, z = defaults[method]
    gamma = gamma or g
    zeta = zeta or z
    d = gamma * n
    sketch = (c_s + a_s * zeta) * m * n + b_s * zeta * m + 2 * d * n ** 2 / (F3 / 4)
    if method == "SAS":
        return sketch
    if method == "SPIR":
        k = iters if iters is not None else k_theory(gamma, "SPIR")
        return sketch + (2 * k + 4) * P
    if method == "Momentum":
        k = iters if iters is not None else k_theory(gamma, "Momentum")
        return sketch + 2 * k * P
    if method == "CQRRPT":
        return sketch + 3 * P + 2 * m * n ** 2 / F3
    raise ValueError(method)
