"""
benchmarks.py -- benchmarks for adaptive_lstsq (adaptive.py) and targeted experiments.

Usage (from the repo root, inside the virtualenv):
    python benchmarks.py suite        # mixed problem suite: does adaptive_lstsq pick the winner?
    python benchmarks.py multirhs     # B in R^{m x k}, k = 1, 10, 50: CQRRPT vs SPIR vs momentum
    python benchmarks.py sparse       # sparse A, 0.1%-5% nonzeros: SPIR (d = 3n) vs CQRRPT-LS
    python benchmarks.py coherent     # coherent A, zeta = 1, 2, 4, 8: who survives a poor sketch
    python benchmarks.py branches     # one targeted input per flowchart node; checks path + accuracy
    python benchmarks.py all
Add --quick for smaller sizes (minutes -> seconds; trends survive, margins shrink).

Each experiment prints a table and writes results/<name>.csv; suite, multirhs, sparse and
coherent also write results/<name>.png.

Accuracy criteria (independent of adaptive_lstsq's own certificate):
  full accuracy  backward error (Karlson-Walden estimate, from an SVD of A, validated in
                 VALIDATION.md) <= max(100 * BE of QRCP, 1e-15), per RHS column, AND
                 ||x|| <= 1e3 ||x_QRCP|| (rejects solutions that fit rounding noise on
                 rank-deficient A, which can have a tiny residual).
  tol given      residual within (1 + tol) of the QRCP residual, per column.
  coherent exp.  forward error against the exact solution of the stored problem (mpmath),
                 divided by u (kappa + kappa^2 ||r||): O(1) = as good as a stable solver.
Note: on Apple Silicon np.longdouble is float64, so this file never relies on long double.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

import adaptive as ad
import randls as rl
from experiments import exact_reference, fe_scale, random_ls_problem

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
QUICK = False

# Reference categorical palette (fixed order, validated: CVD dE >= 11.8 adjacent, light mode).
# Contrast vs white is < 3:1 for slots 2-4, so every series is also direct-labelled and has
# its own marker shape, and every figure's numbers are printed / saved as a table.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def timed(f, reps=3):
    """Warm-up call, then the median of `reps` timed calls (1 call if the warm-up took
    > 2 s).  Returns (seconds, result of the last call)."""
    t0 = time.perf_counter()
    out = f()
    t = time.perf_counter() - t0
    if t > 2.0:
        return t, out
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def quiet(f):
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return f(*a, **k)
    return g


def save_csv(name, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.csv")
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "lines.markersize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def _dodge_labels(ax, items, min_px=11, dx=7):
    """Direct labels at line ends, spread vertically so none overlap.
    items: list of (text, x, y) in data coordinates."""
    if not items:
        return
    ax.figure.canvas.draw()
    tr = ax.transData
    pts = sorted(((tr.transform((x, y))[1], t, x, y) for t, x, y in items))
    ys = [p[0] for p in pts]
    for i in range(1, len(ys)):                       # push up until separated
        ys[i] = max(ys[i], ys[i - 1] + min_px)
    shift = (sum(p[0] for p in pts) - sum(ys)) / len(ys)   # recentre the group
    for (y0, t, x, y), yn in zip(pts, ys):
        ax.annotate(t, (x, y), xytext=(dx, yn + shift - y0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)


def save_fig(fig, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.png")
    fig.savefig(path)
    return path


def sparse_ls_problem(m, n, density, cond=1e4, resid=1e-2, dup_cols=0, k=1, seed=0):
    """
    Sparse A (CSR) with about density*n nonzeros per row in random columns (normal values),
    columns scaled by logspace(0, -log10(cond)), so cond(A) is about `cond`.
    dup_cols=j: the last j columns copy the first j, so rank(A) = n - j exactly.
    B = A X + noise (k columns, or a vector if k=1), noise scaled to resid * ||A X||.
    """
    rng = np.random.default_rng(seed)
    per_row = max(1, int(round(density * n)))
    nnz = m * per_row
    A = sp.csr_matrix((rng.standard_normal(nnz), rng.integers(0, n, nnz),
                       np.arange(0, nnz + 1, per_row)), shape=(m, n))
    A.sum_duplicates()
    d = np.logspace(0, -np.log10(cond), n)
    rng.shuffle(d)
    A = (A @ sp.diags(d)).tocsr()
    if dup_cols:
        A = sp.hstack([A[:, :n - dup_cols], A[:, :dup_cols]]).tocsr()
    X = rng.standard_normal((n, k))
    AX = A @ X
    N = rng.standard_normal((m, k))
    B = AX + resid * N * (np.linalg.norm(AX, axis=0) / np.linalg.norm(N, axis=0))
    return A, (B[:, 0] if k == 1 else B)


def dense_multi_rhs(m, n, cond, resid, k, coherent=False, rank=None, seed=0):
    """random_ls_problem's A, with k right-hand sides B = A X + R (R scaled to resid)."""
    A, b, _, _ = random_ls_problem(m, n, cond, resid, coherent=coherent, rank=rank, seed=seed)
    if k == 1:
        return A, b
    rng = np.random.default_rng(seed + 7)
    X = rng.standard_normal((n, k))
    X /= np.linalg.norm(X, axis=0)
    R = rng.standard_normal((m, k))
    R *= resid / np.linalg.norm(R, axis=0)
    return A, A @ X + R


class Judge:
    """Accuracy oracle for one problem (see module docstring)."""

    def __init__(self, A, B, tol=None):
        self.A = A.toarray() if sp.issparse(A) else A
        self.B = B.reshape(B.shape[0], -1)
        self.tol = tol
        self.svd = np.linalg.svd(self.A, full_matrices=False)
        x, _ = ad._qrcp(self.A, self.B)
        self.xnorm = np.linalg.norm(x, axis=0)
        self.rnorm = np.linalg.norm(self.B - self.A @ x, axis=0)
        self.be_ref = self.be(x)

    def be(self, X):
        X = np.reshape(X, (self.A.shape[1], -1))
        return max(rl.backward_error_kw(self.A, self.B[:, j], X[:, j], self.svd)
                   for j in range(X.shape[1]))

    def __call__(self, X):
        """(ok, measure, label)."""
        X = np.reshape(X, (self.A.shape[1], -1))
        if not np.all(np.isfinite(X)):
            return False, np.inf, "non-finite"
        if self.tol is not None:
            rs = np.max(np.linalg.norm(self.B - self.A @ X, axis=0) / self.rnorm - 1)
            return bool(rs <= self.tol), rs, f"RS={rs:.1e}"
        be = self.be(X)
        big = np.max(np.linalg.norm(X, axis=0) / self.xnorm)
        ok = be <= max(100 * self.be_ref, 1e-15) and big <= 1e3
        return bool(ok), be, f"BE={be:.1e}" + (f" |x|x{big:.0e}" if big > 1e3 else "")


def candidates(tol=None):
    """The fixed solvers the suite compares (all randomized ones at zeta = 8)."""
    g_sas = 1 + 1 / tol if tol else 4.0
    return {
        "QR (dgels)": lambda A, B, s: rl.qr_lstsq(A, B),
        "QRCP (gelsy)": lambda A, B, s: ad._qrcp(A, B),
        "SVD (gelsd)": lambda A, B, s: ad._svd(A, B),
        "SAS": lambda A, B, s: rl.sas(A, B, gamma=g_sas, zeta=8, seed=s),
        "IS-momentum": lambda A, B, s: rl.iterative_sketch(A, B, zeta=8, seed=s),
        "SPIR g=3": lambda A, B, s: rl.spir(A, B, gamma=3, zeta=8, seed=s),
        "SPIR g=12": lambda A, B, s: rl.spir(A, B, gamma=12, zeta=8, seed=s),
        "CQRRPT-LS": lambda A, B, s: rl.cqrrpt_lstsq(A, B, zeta=8, seed=s),
    }


# ---------------------------------------------------------------------------------------
# 1. mixed suite
# ---------------------------------------------------------------------------------------
def suite_problems():
    q = QUICK
    M, Ms = (40_000, 60_000) if q else (100_000, 200_000)
    ns = 400 if q else 1000
    P = [
        ("low accuracy (tol=0.1)", lambda: dense_multi_rhs(2 * M, 200, 1e4, 1e-1, 1), 0.1),
        ("dense, skinny (n=50)", lambda: dense_multi_rhs(2 * M, 50, 1e6, 1e-6, 1), None),
        ("dense, well-conditioned", lambda: dense_multi_rhs(M, 300, 1e3, 1e-8, 1), None),
        ("ill-cond. (1e10) + large residual", lambda: dense_multi_rhs(M, 300, 1e10, 1e-1, 1), None),
        ("dense, multi-RHS (k=50)", lambda: dense_multi_rhs(M, 200, 1e6, 1e-4, 50), None),
        ("sparse 0.5%", lambda: sparse_ls_problem(Ms, ns, 0.005, 1e6), None),
        ("sparse 2%", lambda: sparse_ls_problem(Ms, ns, 0.02, 1e6), None),
        ("sparse 5%, multi-RHS (k=50)", lambda: sparse_ls_problem(Ms, ns, 0.05, 1e4, k=50), None),
        ("rank-deficient dense (300 -> 200)", lambda: dense_multi_rhs(M // 2, 300, 1e6, 1e-4, 1, rank=200), None),
        ("rank-deficient sparse (dup. cols)", lambda: sparse_ls_problem(Ms, ns, 0.01, 1e4, dup_cols=20), None),
        ("coherent dense", lambda: dense_multi_rhs(M, 200, 1e8, 1e-4, 1, coherent=True), None),
        ("small (3000 x 100)", lambda: dense_multi_rhs(3000, 100, 1e6, 1e-4, 1), None),
        ("not tall (4000 x 1500)", lambda: dense_multi_rhs(4000, 1500, 1e4, 1e-4, 1), None),
    ]
    return P


def suite():
    ad.machine_profile()
    rows = []
    print("\nSUITE: every candidate on every problem; 'winner' = fastest candidate that passes"
          " the accuracy test; 'adaptive' time includes inspection, cost model and certificate.")
    for name, build, tol in suite_problems():
        A, B = build()
        m, n = A.shape
        k = 1 if B.ndim == 1 else B.shape[1]
        judge = Judge(A, B, tol)
        res = {}
        for cname, f in candidates(tol).items():
            try:
                t, (x, _) = timed(quiet(lambda: f(A, B, 1)))
                ok, meas, lab = judge(x)
            except Exception as e:  # noqa: BLE001  (a solver failing outright = not accurate)
                t, ok, meas, lab = np.nan, False, np.inf, type(e).__name__
            res[cname] = (t, ok, lab)
        t_ad, (x, info) = timed(quiet(lambda: ad.adaptive_lstsq(A, B, tol=tol, seed=1)))
        ok_ad, _, lab_ad = judge(x)
        okc = {c: v for c, v in res.items() if v[1]}
        win = min(okc, key=lambda c: okc[c][0]) if okc else None
        t_win = okc[win][0] if win else np.nan
        pick = info["method"]
        row = dict(problem=name, m=m, n=n, k=k, sparse=sp.issparse(A), tol=tol, winner=win,
                   winner_s=t_win, adaptive_pick=pick, adaptive_s=t_ad, adaptive_ok=ok_ad,
                   adaptive_acc=lab_ad, ratio=t_ad / t_win,
                   path=" | ".join(info["path"]))
        for c, (t, ok, lab) in res.items():
            row[f"{c} [s]"] = t
            row[f"{c} ok"] = ok
            row[f"{c} acc"] = lab
        rows.append(row)
        print(f"\n  {name}   ({m} x {n}{', sparse %.2f%%' % (100 * A.nnz / m / n) if sp.issparse(A) else ''}"
              f"{', k=%d' % k if k > 1 else ''}{', tol=%g' % tol if tol else ''})")
        for c, (t, ok, lab) in sorted(res.items(), key=lambda z: (not z[1][1], z[1][0])):
            mark = "*" if c == win else " "
            print(f"   {mark} {c:<14}{t * 1e3:9.1f} ms  {'ok  ' if ok else 'FAIL'}  {lab}")
        print(f"   > adaptive -> {pick:<22}{t_ad * 1e3:9.1f} ms  {'ok  ' if ok_ad else 'FAIL'}  "
              f"{lab_ad}   ({t_ad / t_win:.2f}x the winner)")
    print("\nSUMMARY")
    print(f"  {'problem':<36}{'winner':<16}{'adaptive pick':<24}{'adapt/winner':>12}  accurate")
    for r in rows:
        print(f"  {r['problem']:<36}{str(r['winner']):<16}{r['adaptive_pick']:<24}"
              f"{r['ratio']:12.2f}  {'yes' if r['adaptive_ok'] else 'NO'}")
    print("  csv:", save_csv("suite", rows))
    _plot_suite(rows)
    return rows


def _plot_suite(rows):
    """Dot plot: time / winner's time per problem for adaptive and two fixed policies."""
    plt = _plt()
    series = [("adaptive_lstsq", lambda r: (r["adaptive_s"], r["adaptive_ok"]), C1, "o"),
              ("always CQRRPT-LS", lambda r: (r["CQRRPT-LS [s]"], r["CQRRPT-LS ok"]), C2, "s"),
              ("always SPIR (g=12)", lambda r: (r["SPIR g=12 [s]"], r["SPIR g=12 ok"]), C3, "D")]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for j, (lab, get, col, mk) in enumerate(series):
        vals = [get(r) for r in rows]
        t = np.array([v[0] / r["winner_s"] for v, r in zip(vals, rows)])
        ok = np.array([bool(v[1]) for v in vals])
        yy = y + (1 - j) * 0.18
        ax.scatter(t[ok], yy[ok], color=col, marker=mk, s=46, zorder=3, label=lab,
                   edgecolors="white", linewidths=1.2)
        ax.scatter(t[~ok], yy[~ok], facecolors="white", edgecolors=col, marker=mk, s=46,
                   zorder=3, linewidths=1.6)
    ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xscale("log")
    ax.set_yticks(y, [r["problem"] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time / time of the fastest accurate solver  (1 = picked the winner)")
    for r, yy in zip(rows, y):
        ax.annotate(f"{r['adaptive_pick']}", (1, 0), xycoords=("axes fraction", "data"),
                    xytext=(6, yy), textcoords=("offset points", "data"), va="center",
                    fontsize=8, color=INK2)
    ax.set_title("adaptive_lstsq vs fixed policies (hollow = failed the accuracy test)",
                 loc="left", fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=3)
    fig.text(0.995, 0.005, "right column: solver adaptive_lstsq chose", ha="right",
             fontsize=8, color=INK2)
    print("  plot:", save_fig(fig, "suite"))


# ---------------------------------------------------------------------------------------
# 2. multiple right-hand sides
# ---------------------------------------------------------------------------------------
def multirhs(ks=(1, 10, 50)):
    """
    Same A, B with k columns.  Each solver factors / sketches once and treats all k
    columns together (block products), so the comparison is per-RHS amortisation:
      CQRRPT-LS: m n^2 BLAS-3 factorisation once + one M_pre^T B product (cost ~flat in k).
      SPIR / momentum: every CG / momentum step is a block product A^T (A P), so cost ~ k.
    """
    ad.machine_profile()
    q = QUICK
    cases = [("dense 100k x 200, kappa=1e8" if not q else "dense 40k x 200, kappa=1e8",
              lambda k: dense_multi_rhs(40_000 if q else 100_000, 200, 1e8, 1e-4, k)),
             ("sparse 200k x 1000, 1%" if not q else "sparse 60k x 400, 1%",
              lambda k: sparse_ls_problem(60_000 if q else 200_000, 400 if q else 1000, 0.01, 1e6, k=k))]
    meths = {
        "SPIR": lambda A, B: rl.spir(A, B, gamma=12 if not sp.issparse(A) else 3, zeta=8, seed=1),
        "IS-momentum": lambda A, B: rl.iterative_sketch(A, B, zeta=8, seed=1),
        "CQRRPT-LS": lambda A, B: rl.cqrrpt_lstsq(A, B, zeta=8, seed=1),
        "QR (dgels)": lambda A, B: rl.qr_lstsq(A, B),
    }
    rows = []
    print("\nMULTI-RHS: total time [ms] (time per RHS); accuracy = certificate rho (stable ~1e-16)")
    for cname, build in cases:
        print(f"\n  {cname}   (SPIR uses gamma={'3' if 'sparse' in cname else '12'})")
        print(f"  {'k':>4}" + "".join(f"{mn:>24}" for mn in meths) + f"{'adaptive_lstsq':>34}")
        for k in ks:
            A, B = build(k)
            line = f"  {k:>4}"
            for mn, f in meths.items():
                t, (x, _) = timed(quiet(lambda: f(A, B)))
                rho = ad.certificate(A, B, x)
                rows.append(dict(case=cname, k=k, method=mn, seconds=t, per_rhs_ms=1e3 * t / k, cert=rho))
                line += f"{t * 1e3:10.1f} ({1e3 * t / k:6.1f}) {rho:5.0e}"
            t, (x, info) = timed(quiet(lambda: ad.adaptive_lstsq(A, B, seed=1)))
            rows.append(dict(case=cname, k=k, method="adaptive_lstsq", seconds=t, per_rhs_ms=1e3 * t / k,
                             cert=info.get("cert"), pick=info["method"]))
            line += f"{t * 1e3:10.1f} ({1e3 * t / k:6.1f}) -> {info['method']}"
            print(line)
        sub = [r for r in rows if r["case"] == cname]
        for k in ks:
            t = {r["method"]: r["seconds"] for r in sub if r["k"] == k}
            print(f"    k={k:<3} CQRRPT-LS speed-up: vs SPIR {t['SPIR'] / t['CQRRPT-LS']:5.2f}x,"
                  f" vs momentum {t['IS-momentum'] / t['CQRRPT-LS']:5.2f}x")
    print("  csv:", save_csv("multirhs", rows))
    _plot_lines(rows, "case", "k", "per_rhs_ms", ["SPIR", "IS-momentum", "CQRRPT-LS", "QR (dgels)"],
                "number of right-hand sides k", "time per right-hand side [ms]",
                "Multiple right-hand sides: amortising one factorisation", "multirhs", xticks=ks)
    return rows


def _plot_lines(rows, panel_key, xkey, ykey, methods, xlabel, ylabel, title, name, xticks=None,
                logx=True):
    """Small multiples (one panel per case), one line per method, direct labels at the right
    end, adaptive_lstsq's choice ringed in black."""
    plt = _plt()
    panels = list(dict.fromkeys(r[panel_key] for r in rows))
    fig, axes = plt.subplots(1, len(panels), figsize=(max(5.2 * len(panels), 7.5), 4.2), squeeze=False)
    styles = dict(zip(methods, [(C1, "o"), (C2, "s"), (C3, "D"), (C4, "^")]))
    for ax, pan in zip(axes[0], panels):
        sub = [r for r in rows if r[panel_key] == pan]
        labels = []
        for mth in methods:
            pts = sorted((r[xkey], r[ykey]) for r in sub if r["method"] == mth)
            if not pts:
                continue
            col, mk = styles[mth]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=col, marker=mk, label=mth, markeredgecolor="white",
                    markeredgewidth=1.0)
            labels.append((mth, xs[-1], ys[-1]))
        ad_pts = sorted((r[xkey], r[ykey]) for r in sub if r["method"] == "adaptive_lstsq")
        if ad_pts:             # adaptive_lstsq's own measured time (incl. its overhead)
            xs, ys = zip(*ad_pts)
            ax.scatter(xs, ys, s=150, facecolors="none", edgecolors=INK, linewidths=1.3,
                       zorder=4, label="adaptive_lstsq (own time)")
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib import ticker
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        if xticks:
            ax.set_xticks(xticks, [str(v) for v in xticks])
            ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_title(pan, loc="left", fontsize=10)
        ax.margins(x=0.25)
        _dodge_labels(ax, labels)
    axes[0][0].set_ylabel(ylabel)
    h, lab = axes[0][0].get_legend_handles_labels()
    seen = dict(zip(lab, h))
    fig.legend(seen.values(), seen.keys(), loc="lower left", bbox_to_anchor=(0.0, 1.0),
               ncol=min(len(seen), 3 if len(panels) == 1 else 5))
    fig.suptitle(title, x=0.01, ha="left", y=1.15 if len(panels) == 1 else 1.12, fontsize=11)
    print("  plot:", save_fig(fig, name))


# ---------------------------------------------------------------------------------------
# 3. sparse A
# ---------------------------------------------------------------------------------------
def sparse_exp(densities=(0.001, 0.005, 0.01, 0.02, 0.05)):
    """
    SPIR needs only products with A (nnz work each) and a sketch of size d = gamma n;
    CQRRPT-LS must densify A (8 m n bytes) and run dense BLAS-3 (m n^2).  gamma = 3 keeps
    the sketch QR (2 d n^2) small at the price of ~2x more (cheap) CG iterations.
    """
    ad.machine_profile()
    m, n = (60_000, 400) if QUICK else (200_000, 1000)
    meths = {
        "SPIR g=3": lambda A, b: rl.spir(A, b, gamma=3, zeta=8, seed=1),
        "SPIR g=12": lambda A, b: rl.spir(A, b, gamma=12, zeta=8, seed=1),
        "CQRRPT-LS": lambda A, b: rl.cqrrpt_lstsq(A, b, zeta=8, seed=1),
        "QR (dgels)": lambda A, b: rl.qr_lstsq(A, b),
    }
    rows = []
    print(f"\nSPARSE A: {m} x {n}, kappa = 1e6; time [ms]; memory = A's storage vs a dense copy")
    print(f"  {'density':>8}{'nnz':>11}" + "".join(f"{k:>13}" for k in meths)
          + f"{'adaptive':>11}  {'pick':<22}{'CSR MB':>8}{'dense MB':>9}  SPIR g=3 breakdown")
    for dn in densities:
        A, b = sparse_ls_problem(m, n, dn, 1e6)
        line = f"  {dn:8.3%}{A.nnz:11d}"
        br = None
        for mn, f in meths.items():
            t, (x, info) = timed(quiet(lambda: f(A, b)))
            rho = ad.certificate(A, b, x)
            rows.append(dict(case=f"sparse {m} x {n}", density=dn, nnz=A.nnz, method=mn, seconds=t, cert=rho))
            line += f"{t * 1e3:13.1f}"
            if mn == "SPIR g=3":
                br = {kk: round(v * 1e3) for kk, v in info["timings"].items() if kk != "total"}
                br["iters"] = info["inner_iters"]
        t, (x, info) = timed(quiet(lambda: ad.adaptive_lstsq(A, b, seed=1)))
        rows.append(dict(case=f"sparse {m} x {n}", density=dn, nnz=A.nnz, method="adaptive_lstsq",
                         seconds=t, cert=info.get("cert"), pick=info["method"]))
        csr_mb = (A.data.nbytes + A.indices.nbytes + A.indptr.nbytes) / 1e6
        print(line + f"{t * 1e3:11.1f}  {info['method']:<22}{csr_mb:8.0f}{8 * m * n / 1e6:9.0f}  {br}")
    for dn in densities:
        t = {r["method"]: r["seconds"] for r in rows if r["density"] == dn}
        print(f"    {dn:6.2%}: SPIR(g=3) is {t['CQRRPT-LS'] / t['SPIR g=3']:4.1f}x faster than CQRRPT-LS,"
              f" {t['SPIR g=12'] / t['SPIR g=3']:4.2f}x faster than SPIR(g=12)")
    print("  certificates (all methods):", f"max {max(r['cert'] for r in rows):.1e}")
    print("  csv:", save_csv("sparse", rows))
    for r in rows:
        r["density_pct"] = 100 * r["density"]
        r["case"] = f"sparse A, {m} x {n}"
    _plot_lines(rows, "case", "density_pct", "seconds", list(meths), "nonzeros [% of entries]",
                "time [s]", "Sparse A: SPIR only multiplies by A; CQRRPT-LS densifies", "sparse",
                xticks=[100 * d for d in densities])
    return rows


# ---------------------------------------------------------------------------------------
# 4. coherent matrices vs sketch sparsity zeta
# ---------------------------------------------------------------------------------------
def coherent(zetas=(1, 2, 4, 8), seeds=5):
    """
    Coherent A (n rows carry almost all the leverage) vs an incoherent control, sketched
    with zeta nonzeros per column.  FE/scale = forward error vs the exact solution, / u(k + k^2|r|).
    A sketch that misses a high-leverage row loses a direction of range(A):
      momentum (heavy ball, fixed alpha/beta) leaves its convergence region and diverges;
      CQRRPT reads the rank off the sketch and reports a wrong (too small) rank;
      SPIR's CG (a Krylov method) absorbs a few bad eigenvalues with extra iterations.
    """
    m, n, cond, resid = (10_000, 50, 1e6, 1e-4) if QUICK else (20_000, 100, 1e6, 1e-4)
    meths = {
        "IS-momentum (g=20)": lambda A, b, z, s: rl.iterative_sketch(A, b, gamma=20, zeta=z, seed=s),
        "SPIR (g=12)": lambda A, b, z, s: rl.spir(A, b, gamma=12, zeta=z, seed=s),
        "CQRRPT-LS (g=1.25)": lambda A, b, z, s: rl.cqrrpt_lstsq(A, b, gamma=1.25, zeta=z, seed=s),
    }
    CAP = 1e12      # FE/scale at or above this (or non-finite) is drawn as 'failed'
    rows = []
    print(f"\nCOHERENT: m={m}, n={n}, kappa={cond:.0e}, |r|={resid:.0e}; FE/scale median [max]"
          f" over {seeds} sketches; rank = CQRRPT's detected rank (true {n});"
          f" cert = adaptive's certificate (fails > {ad.CERT_TOL:.0e})")
    for coh in (True, False):
        A, b, _, _ = random_ls_problem(m, n, cond, resid, coherent=coh, seed=0)
        t0 = time.perf_counter()
        xe = exact_reference(A, b)
        rn = np.linalg.norm(b - A @ xe)
        scale = fe_scale(cond, rn / (np.linalg.norm(A, 2) * np.linalg.norm(xe)))
        lev = np.sum(np.linalg.qr(A)[0] ** 2, axis=1)
        print(f"\n  {'COHERENT' if coh else 'incoherent'} A: max leverage {lev.max():.2f}"
              f" (uniform would be n/m = {n / m:.4f});  exact reference {time.perf_counter() - t0:.0f} s")
        print(f"  {'method':<21}" + "".join(f"{'zeta=%d' % z:>30}" for z in zetas))
        for mn, f in meths.items():
            line = f"  {mn:<21}"
            for z in zetas:
                fe, rk, ce = [], [], []
                for s in range(seeds):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        with np.errstate(all="ignore"):
                            try:
                                x, info = f(A, b, z, 100 + s)
                            except Exception:  # noqa: BLE001
                                x, info = np.full(n, np.nan), {}
                    e = rl.forward_error(x, xe) / scale if np.all(np.isfinite(x)) else np.inf
                    fe.append(e if np.isfinite(e) else np.inf)
                    rk.append(info.get("rank", n))
                    ce.append(ad.certificate(A, b, x) if np.all(np.isfinite(x)) else np.inf)
                med, mx = float(np.median(fe)), float(np.max(fe))
                rows.append(dict(matrix="coherent" if coh else "incoherent", method=mn, zeta=z,
                                 fe_scale_median=med, fe_scale_max=mx, rank_median=float(np.median(rk)),
                                 rank_min=int(np.min(rk)), cert_max=float(np.max(ce)),
                                 n_failed=int(np.sum(~(np.array(fe) < CAP)))))
                cell = f"{med:8.1e} [{mx:7.1e}]"
                if "CQRRPT" in mn:
                    cell += f" r={int(np.min(rk))}"
                cell += f" c={np.max(ce):.0e}"
                line += f"{cell:>30}"
            print(line)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x, info = ad.adaptive_lstsq(A, b, seed=1)
        e = rl.forward_error(x, xe) / scale
        rows.append(dict(matrix="coherent" if coh else "incoherent", method="adaptive_lstsq",
                         zeta=ad.ZETA, fe_scale_median=e, fe_scale_max=e, pick=info["method"]))
        print(f"  adaptive_lstsq (zeta={ad.ZETA} + certificate) -> {info['method']}: FE/scale {e:.1e}")
    print("  csv:", save_csv("coherent", rows))
    _plot_coherent(rows, zetas, n, CAP)
    return rows


def _plot_coherent(rows, zetas, n, CAP):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3),
                             gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.38))
    styles = {"IS-momentum (g=20)": (C1, "o"), "SPIR (g=12)": (C2, "s"), "CQRRPT-LS (g=1.25)": (C3, "D")}
    top = CAP * 10
    for ax, mat in zip(axes[:2], ("coherent", "incoherent")):
        for mn, (col, mk) in styles.items():
            sub = sorted((r for r in rows if r["matrix"] == mat and r["method"] == mn), key=lambda r: r["zeta"])
            z = np.array([r["zeta"] for r in sub])
            med = np.array([r["fe_scale_median"] for r in sub])
            mx = np.array([r["fe_scale_max"] for r in sub])
            fail = ~(med < CAP)
            medp = np.where(fail, top, med)
            mxp = np.where(~(mx < CAP), top, mx)
            ax.vlines(z, medp, mxp, color=col, lw=1.2, alpha=0.6)
            ax.plot(z, medp, color=col, marker=mk, label=mn, markeredgecolor="white", markeredgewidth=1)
            ax.scatter(z[fail], medp[fail], facecolors="white", edgecolors=col, marker=mk, s=60, zorder=4,
                       linewidths=1.6)
        ax.axhspan(CAP, top * 3, color="#f3f3f3", zorder=0)
        ax.text(10.5, top * 1.6, "failed (diverged / wrong answer)", fontsize=8, color=INK2,
                ha="right", va="center")
        ax.axhline(1, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(8.2, 1.4, "stable-solver level", fontsize=7, color=INK2, ha="right")
        ax.set_xscale("log", base=2)
        ax.set_xticks(zetas, [str(z) for z in zetas])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.set_ylim(1e-7, top * 3)
        ax.set_xlim(0.85, 11)
        _dodge_labels(ax, [(mn.split(" (")[0], zetas[-1],
                            [r for r in rows if r["matrix"] == mat and r["method"] == mn
                             and r["zeta"] == zetas[-1]][0]["fe_scale_median"]) for mn in styles])
        ax.set_xlabel("sketch nonzeros per column, zeta")
        ax.set_title(f"{mat} A: forward error / u(k + k^2 |r|)", loc="left", fontsize=10)
    axes[0].set_ylabel("median (dot) and max (whisker) over sketches")
    ax = axes[2]
    for j, mat in enumerate(("coherent", "incoherent")):
        sub = sorted((r for r in rows if r["matrix"] == mat and r["method"].startswith("CQRRPT")),
                     key=lambda r: r["zeta"])
        x = np.arange(len(sub)) + (j - 0.5) * 0.38
        vals = [int(r["rank_min"]) for r in sub]
        ax.bar(x, vals, width=0.36, color=C3 if mat == "coherent" else "#b8b8b8", label=f"{mat} A",
               edgecolor="white", linewidth=2)
        if mat == "coherent":            # the control is 100 everywhere (dashed line)
            for xi, v in zip(x, vals):
                ax.text(xi, v + 1.5, str(v), ha="center", fontsize=8)
    ax.axhline(n, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xticks(np.arange(len(zetas)), [str(z) for z in zetas])
    ax.set_xlabel("zeta")
    ax.set_ylim(0, n * 1.15)
    ax.set_title(f"CQRRPT's detected rank (worst sketch; true = {n})", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)
    fig.suptitle("Coherent matrices: a sparse sketch with too few nonzeros per column loses directions",
                 x=0.01, ha="left", y=1.1, fontsize=11)
    print("  plot:", save_fig(fig, "coherent"))


# ---------------------------------------------------------------------------------------
# 5. one targeted input per flowchart node
# ---------------------------------------------------------------------------------------
def branches():
    """Construct an input for every flowchart exit, check the node reached and the answer."""
    ad.machine_profile()
    q = QUICK
    M = 40_000 if q else 100_000
    cases = []

    def case(label, expect_method, expect_node, build, tol=None, min_norm=False, patch=None):
        cases.append((label, expect_method, expect_node, build, tol, min_norm, patch))

    case("N1 small (800 x 30)", "QRCP", "N1:", lambda: dense_multi_rhs(800, 30, 1e6, 1e-4, 1))
    case("N1 not tall", "QRCP", "N1:", lambda: dense_multi_rhs(3000, 1000, 1e4, 1e-4, 1))
    case("N2 min_norm (rank-deficient)", "SVD", "N2:",
         lambda: dense_multi_rhs(M // 4, 100, 1e6, 1e-4, 1, rank=60), min_norm=True)
    case("N3 low accuracy -> SAS", "SAS", "N3: tol", lambda: dense_multi_rhs(M, 200, 1e8, 1e-2, 1), tol=0.1)
    case("N3 tol too tight for SAS", "CQRRPT-LS", "sketch (",
         lambda: dense_multi_rhs(M // 4, 200, 1e4, 1e-2, 1), tol=0.01)
    case("N4 -> QR (skinny)", "QR", "-> QR", lambda: dense_multi_rhs(2 * M, 40, 1e6, 1e-4, 1))
    case("N4 -> CQRRPT-LS (dense)", "CQRRPT-LS", "-> CQRRPT-LS", lambda: dense_multi_rhs(M, 300, 1e8, 1e-4, 1))
    case("N4 -> CQRRPT-LS (sparse, k=50)", "CQRRPT-LS", "-> CQRRPT-LS",
         lambda: sparse_ls_problem(60_000 if q else 200_000, 400 if q else 1000, 0.05, 1e4, k=50))
    case("N4 memory guard -> SPIR", "SPIR", "does not fit",
         lambda: dense_multi_rhs(M // 2, 200, 1e6, 1e-4, 1), patch=("MEM_FRACTION", 1e-9))
    case("N5 ok -> SPIR (sparse)", "SPIR", "N5: rcond(R) =",
         lambda: sparse_ls_problem(60_000 if q else 200_000, 400 if q else 1000, 0.005, 1e6))
    case("N5 rank-deficient sparse -> CQRRPT", "CQRRPT-LS", "rank deficient",
         lambda: sparse_ls_problem(60_000 if q else 200_000, 400 if q else 1000, 0.005, 1e4, dup_cols=10))
    case("N6 certificate fallback (zeta=1, coherent)", "QRCP (gelsy) [fallback]", "N6: certificate",
         lambda: dense_multi_rhs(20_000, 100, 1e6, 1e-4, 1, coherent=True), patch=("ZETA", 1))

    rows = []
    print("\nBRANCHES: one input per flowchart exit")
    print(f"  {'case':<44}{'chose':<26}{'node ok':>8}{'accurate':>10}  {'accuracy':<16}{'time':>9}")
    for label, em, node, build, tol, mn, patch in cases:
        A, B = build()
        judge = Judge(A, B, tol)
        old = None
        if patch:
            old = getattr(ad, patch[0])
            setattr(ad, patch[0], patch[1])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                x, info = ad.adaptive_lstsq(A, B, tol=tol, min_norm=mn, seed=3)
                t = time.perf_counter() - t0
        finally:
            if patch:
                setattr(ad, patch[0], old)
        acc_ok, _, lab = judge(x)
        if mn:              # min-norm: compare with the SVD solution directly
            xs = np.linalg.lstsq(judge.A, judge.B, rcond=None)[0].ravel()
            err = np.linalg.norm(x - xs) / np.linalg.norm(xs)
            acc_ok, lab = acc_ok and err < 1e-8, f"vs SVD {err:.0e}"
        path = " | ".join(info["path"])
        node_ok = info["method"].startswith(em) and node in path
        rows.append(dict(case=label, expected=em, chose=info["method"], node_ok=node_ok,
                         accurate=acc_ok, accuracy=lab, seconds=t, path=path))
        print(f"  {label:<44}{info['method']:<26}{'yes' if node_ok else 'NO':>8}"
              f"{'yes' if acc_ok else 'NO':>10}  {lab:<16}{t * 1e3:8.0f}ms")
    n_ok = sum(r["node_ok"] and r["accurate"] for r in rows)
    print(f"  {n_ok}/{len(rows)} branches reached as designed with an accurate answer")
    print("  csv:", save_csv("branches", rows))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all",
                    choices=["suite", "multirhs", "sparse", "coherent", "branches", "all"])
    ap.add_argument("--quick", action="store_true", help="smaller problems")
    a = ap.parse_args()
    QUICK = a.quick
    run = {"suite": suite, "multirhs": multirhs, "sparse": sparse_exp, "coherent": coherent,
           "branches": branches}
    for name, f in run.items():
        if a.what in (name, "all"):
            f()
    sys.stdout.flush()
