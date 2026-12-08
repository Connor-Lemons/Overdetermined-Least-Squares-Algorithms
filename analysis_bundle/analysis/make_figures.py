"""make_figures.py -- all report figures (PDF + PNG) from results/*.json."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from costmodel import predict, fit_qr_rate, calibrate_sketch, k_theory

U = 2.0 ** -53
# Validated categorical palette (slots 1-4, fixed order) + neutral baseline; marker = secondary encoding.
STY = {
    "SPIR":     dict(color="#257de0", marker="o"),
    "Momentum": dict(color="#f47230", marker="s"),
    "CQRRPT":   dict(color="#00b894", marker="^"),
    "SAS":      dict(color="#f2a600", marker="D"),
    "QR":       dict(color="#4d4d4d", marker="X"),
}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 6, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=200)
    plt.close(fig)


def theta_of(res):
    """theta = kappa * ||r|| / (||A|| ||x||), recovered from the FE scale u(k + k^2 rho)."""
    k = res["diag"]["kappa"]
    rho = (res["fe_scale"] / U - k) / k ** 2
    return k * max(rho, 0)


# ---------------------------------------------------------------- Fig 1: accuracy & stability
e1 = json.load(open("results/e1_accuracy.json"))
fams = list(e1)
labels = {"cheb": "Cheb.", "kernel-lownoise": "Kernel\nlow noise",
          "kernel-highnoise": "Kernel\nhigh noise", "mono": "Monomial",
          "cheb-clustered": "Clustered"}
meths = ["QR", "SAS", "Momentum", "SPIR", "CQRRPT"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
for ax, key, ttl in ((axes[0], "fe_rel", "Forward error / conditioning scale"),
                     (axes[1], "be", "Backward error  ‖ΔA‖/‖A‖")):
    for j, mth in enumerate(meths):
        xs = np.arange(len(fams)) + (j - 2) * 0.14
        vals = [[r[key] for r in e1[f]["methods"][mth]] for f in fams]
        med = [np.median(v) for v in vals]
        lo = [med[i] - min(v) for i, v in enumerate(vals)]
        hi = [max(v) - med[i] for i, v in enumerate(vals)]
        ax.errorbar(xs, med, yerr=[lo, hi], fmt=STY[mth]["marker"], color=STY[mth]["color"],
                    ms=5, elinewidth=1, capsize=0, label=mth, mec="white", mew=0.6)
    ax.set_yscale("log"); ax.set_xticks(range(len(fams))); ax.set_xticklabels([labels[f] for f in fams], fontsize=7)
    ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
axes[0].axhline(1, color=TXT2, lw=0.8, ls="--"); axes[0].text(4.45, 1.6, "backward-stable\nlevel", fontsize=7, color=TXT2, ha="right")
axes[1].axhline(U, color=TXT2, lw=0.8, ls="--"); axes[1].text(4.45, U * 1.6, "u", fontsize=7, color=TXT2, ha="right")
axes[1].legend(loc="upper right", ncol=1, bbox_to_anchor=(1.32, 1.0))
fig.suptitle("Accuracy on the regression problems (m = 20,000; median and range over 5 sketches)", x=0.01, y=1.04, ha="left", fontsize=9.5)
fig.subplots_adjust(wspace=0.3)
save(fig, "fig1_accuracy")

# ---------------------------------------------------------------- Fig 2: momentum backward error vs theta
e1b = json.load(open("results/e1b_theta.json"))
rows = e1b["rows"]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
th = np.array([r["theta"] for r in rows])
for key, mth in (("be_mom", "Momentum"), ("be_spir", "SPIR"), ("be_qr", "QR")):
    ax.plot(th, [r[key] for r in rows], ls="none", label=mth, mec="white", mew=0.6, **STY[mth])
p = e1b["fit"]; tt = np.logspace(2.5, 9.3, 50)
ax.plot(tt, 10 ** (p[1] + p[0] * np.log10(tt)), color=STY["Momentum"]["color"], lw=1, ls="--")
ax.text(3e6, 10 ** (p[1] + p[0] * np.log10(3e6)) / 12, f"fit (θ > 1): ∝ θ^{p[0]:.2f}", color=TXT2, fontsize=7.5)
app = [theta_of(e1[f]) for f in fams if theta_of(e1[f]) > 0]
for v in app:
    ax.axvline(v, color=TXT2, lw=0.6, ymax=0.06)
ax.text(min(app), 3e-19, "regression problems", fontsize=7, color=TXT2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-19, 1e-10)
ax.set_xlabel("θ = κ(A) ‖r‖ / (‖A‖ ‖x‖)"); ax.set_ylabel("backward error")
ax.set_title("Momentum is backward stable until θ ≳ 100", loc="left")
ax.legend(loc="upper left")
save(fig, "fig2_theta")

# ---------------------------------------------------------------- Fig 3: cost per entry vs n (crossover)
e2 = json.load(open("results/e2_crossover.json")); e3 = json.load(open("results/e3_tuning.json"))
mc, runs = e2["machine"], e2["runs"]
qfit = fit_qr_rate(runs); sk = calibrate_sketch(runs, e3["zeta"])
fig, ax = plt.subplots(figsize=(5.2, 3.3))
ns = np.geomspace(40, 500, 60)
for mth in ("QR", "SPIR", "Momentum", "CQRRPT"):
    big = [r for r in runs if r["m"] * r["n"] >= 1e7]
    ax.plot([r["n"] for r in big], [1e9 * r[mth]["t"] / (r["m"] * r["n"]) for r in big], ls="none",
            mec="white", mew=0.6, label=mth, **STY[mth])
    ax.plot(ns, [1e9 * predict(200_000, n, mth, mc, qfit, sk=sk) / (200_000 * n) for n in ns],
            color=STY[mth]["color"], lw=1.2, alpha=0.8)
ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400]); ax.set_xticklabels(["50", "100", "200", "400"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("n (columns)"); ax.set_ylabel("time per entry of A  [ns]")
ax.set_title("Cost per matrix entry: QR grows with n, sketch-and-iterate is flat", loc="left")
ax.legend(loc="upper left"); ax.set_ylim(0, None)
ax.text(0.99, 0.02, "markers: measured (m·n ≥ 10⁷, 2 threads); lines: cost model at m = 200,000",
        transform=ax.transAxes, ha="right", fontsize=7, color=TXT2)
save(fig, "fig3_cost_per_entry")

# ---------------------------------------------------------------- Fig 4: time vs gamma
G = e3["gamma"]
sizes = sorted({(r["m"], r["n"]) for r in G}, key=lambda s: (-s[0], s[1]))
fig, axes = plt.subplots(1, len(sizes), figsize=(7.2, 2.7), sharey=True)
for ax, (m, n) in zip(axes, sizes):
    rs = [r for r in G if r["m"] == m and r["n"] == n]
    g = [r["gamma"] for r in rs]
    for mth in ("SPIR", "Momentum"):
        ax.plot(g, [r[mth]["t"] / r["t_qr"] for r in rs], mec="white", mew=0.6, label=mth, **STY[mth])
    cq = [r for r in e3["cqrrpt"] if r["m"] == m and r["n"] == n]
    ax.plot([r["gamma"] for r in cq], [r["t"] / r["t_qr"] for r in cq], mec="white", mew=0.6, label="CQRRPT", **STY["CQRRPT"])
    ax.axhline(1, color=STY["QR"]["color"], lw=0.8, ls="--")
    for gd, lab in ((12, "SPIR\ndefault"), (20, "Mom.\ndefault"), (2, "Ski-LLS /\nLSRN")):
        ax.axvline(gd, color=TXT2, lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xticks([2, 4, 12, 40, 160]); ax.set_xticklabels(["2", "4", "12", "40", "160"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"m = {m:,}, n = {n}", loc="left"); ax.set_xlabel("γ = d / n")
axes[0].set_ylabel("time / QR time"); axes[0].text(1.02, 1.03, "QR", color=TXT2, fontsize=7)
axes[-1].legend(loc="upper right")
axes[0].text(2.1, 0.12, "dotted: γ = 2, 12, 20", fontsize=7, color=TXT2)
axes[0].set_ylim(0, None)
fig.suptitle("Run time vs sketch size: a wide, flat optimum (γ ≈ 8–80); small sketches are slow", x=0.01, y=1.04, ha="left", fontsize=9.5)
save(fig, "fig4_gamma")

# ---------------------------------------------------------------- Fig 5: iterations vs gamma (theory)
fig, ax = plt.subplots(figsize=(4.4, 2.9))
rs = [r for r in G if r["m"] == 200_000 and r["n"] == 200]
g = np.array([r["gamma"] for r in rs]); gg = np.geomspace(2, 160, 80)
for mth in ("SPIR", "Momentum"):
    lab = "SPIR (measured, adaptive CG stop)" if mth == "SPIR" else "Momentum (fixed count from the formula)"
    ax.plot(g, [r[mth]["iters"] for r in rs], ls="none", mec="white", mew=0.6, label=lab, **STY[mth])
ax.plot(gg, [k_theory(x, "Momentum") for x in gg], color=STY["Momentum"]["color"], lw=1, label="ln(1/u)/ln(1/η) + 5  (η = γ^-1/2)")
ax.plot(gg, [np.log(1 / U) / np.log(1 / (1 / np.sqrt(x))) for x in gg], color=STY["SPIR"]["color"], lw=1, ls="--", label="ln(1/u)/ln(1/η)")
ax.set_xscale("log"); ax.set_xlabel("γ = d / n"); ax.set_ylabel("iterations")
ax.set_xticks([2, 4, 12, 40, 160]); ax.set_xticklabels(["2", "4", "12", "40", "160"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_title("Iterations fall only like 1/ln γ  (m = 200,000, n = 200)", loc="left"); ax.legend(loc="upper right", fontsize=7)
save(fig, "fig5_iterations")

# ---------------------------------------------------------------- Fig 6: SAS accuracy vs sketch size
S = e3["sas"]
fig, ax = plt.subplots(figsize=(4.4, 2.9))
g = [r["gamma"] for r in S]
ax.plot(g, [r["rs"] for r in S], ls="none", mec="white", mew=0.6, label="measured (median of 5)", **STY["SAS"])
gg = np.geomspace(1.4, 70, 80)
ax.plot(gg, [np.sqrt(1 + 200 / (x * 200 - 201)) - 1 for x in gg], color=TXT2, lw=1, label="Gaussian theory √(1+n/(d−n−1)) − 1")
for r in S:
    ax.annotate(f"{r['t_qr'] / r['t']:.0f}×", (r["gamma"], r["rs"]), textcoords="offset points", xytext=(4, 4), fontsize=6.5, color=TXT2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("γ = d / n"); ax.set_ylabel("residual excess (‖r‖−‖r*‖)/‖r*‖")
ax.set_xticks([1.5, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1.5", "2", "4", "8", "16", "32", "64"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_title("Sketch-and-solve: accuracy vs sketch size\n(labels: speedup over QR; m = 200,000, n = 200)", loc="left")
ax.legend(loc="lower left", fontsize=7)
save(fig, "fig6_sas")
print("figures written")
