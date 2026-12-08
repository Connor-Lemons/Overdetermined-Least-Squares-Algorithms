"""
flowchart_discovery.py -- empirical discovery of every `????` in HYPOTHESIS-1.md.

Five solvers only (all from randls.py):
    QR (Householder, LAPACK dgels with optimal workspace), SAS, IS-Momentum, SPIR, CQRRPT-LS.
No SVD / QRCP solver, no machine profile, no fallback logic is *tested* here.  (An SVD is used
only as a measuring instrument: the Karlson-Walden backward error needs one.)

Usage
-----
    python flowchart_discovery.py --threads all            # everything (about an hour)
    python flowchart_discovery.py --threads 1 --out results/flowchart_discovery_t1
    python flowchart_discovery.py --exp 3,5                # only some experiments
    python flowchart_discovery.py --summary-only           # rebuild the summary from saved CSVs
    python flowchart_discovery.py --quick                  # small sizes (smoke test, ~2 min)

Experiments (numbering as in testing-prompt.md; Exp. 3 runs first because it fixes zeta):
    1  N1 + Leaf 1   shape m/n and width n: randomized vs Householder QR
    2  N2 + Leaf 2   residual tolerance at which sketch-and-solve stops being the fastest
    3  Step 0        (a) coherence vs zeta, (b) accuracy of kappa_hat and r_hat
    4  N3 + Leaf 3   rank-deficient vs ill-conditioned boundary
    5  N4 + Leaf 4   density x number of right-hand sides (and SPIR's gamma)
    6  N5 + L5 / L6  kappa x ||r*||/||b||: where IS-Momentum loses backward stability
    7  N6            certificate cutoff, aggregated over every run of 1-6

Per run we record: median wall-clock (ms), forward error FE, residual suboptimality RS,
backward error BE (Karlson-Walden), certificate rho, and
    backward-stable pass:  finite  and  BE <= 1e-13  and  ||x|| <= 1e3 ||x_ref||
    forward-stable pass:   finite  and  FE <= 10 * FE(QR)
All raw tables go to results/flowchart_discovery/*.csv; the summary also to summary.txt and
thresholds.json.

Reference solutions.  np.longdouble is plain double on Windows, and exact rational arithmetic
is too slow at m = 1e5, so the reference is computed by Bjorck's augmented-system iterative
refinement with residuals evaluated in double-double arithmetic (error-free transformations).
It is validated against experiments.exact_reference in test_meta.py.  When A is numerically
rank deficient (kappa*u >= 1e-3) "the" solution is not defined to working accuracy; the
reference is then the truncated-SVD (minimum-norm) solution and FE is reported but flagged.
"""

from __future__ import annotations

import os
import sys


def _early_threads(argv):
    t = "all"
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            t = argv[i + 1]
        elif a.startswith("--threads="):
            t = a.split("=", 1)[1]
    return t


if __name__ == "__main__":                 # BLAS reads these when it is first loaded
    _T = _early_threads(sys.argv[1:])
    if _T != "all":
        for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[_v] = str(int(_T))

import argparse
import collections
import csv
import glob
import json
import math
import platform
import time
import warnings

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse as sp

import randls as rl

U = rl.U_ROUND
EPS = rl.EPS
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "results", "flowchart_discovery")

BE_PASS = 1e-13          # backward-stable pass:  BE <= 1e-13 ...
BLOWUP = 1e3             # ... and ||x|| <= 1e3 ||x_ref||
FE_FACTOR = 10.0         # forward-stable pass:   FE <= 10 * FE(QR)
STEP0_GAMMA = 3.0        # sketch size d = 3n used for the Step-0 diagnostics of every case
LONG_S = 2.0             # a run longer than this is timed once (no warm-up / repetitions)
FAST_S = 0.02            # a run shorter than this gets extra repetitions
N_FE_COLS = 2            # right-hand sides with a double-double reference (FE / RS columns)
RANDOMIZED = ("IS-Momentum", "SPIR", "CQRRPT-LS")
FAMILIES = ("QR", "SAS", "IS-Momentum", "SPIR", "CQRRPT-LS")


def log(*a):
    print(*a, flush=True)


# =========================================================================================
# Threads and hardware
# =========================================================================================
def _ctypes_openblas(n):
    """Set / read the OpenBLAS thread count without threadpoolctl (numpy and scipy wheels
    each bundle their own OpenBLAS)."""
    import ctypes
    out = []
    for pkg in (np, scipy):
        pdir = os.path.dirname(pkg.__file__)
        pats = [os.path.join(os.path.dirname(pdir), pkg.__name__ + ".libs", "*openblas*"),
                os.path.join(pdir, ".libs", "*openblas*"), os.path.join(pdir, ".dylibs", "*openblas*")]
        for f in sorted({g for p in pats for g in glob.glob(p)}):
            try:
                lib = ctypes.CDLL(f)
            except OSError:
                continue
            for pre in ("scipy_openblas", "openblas"):
                for suf in ("64_", "", "_64", "64"):
                    try:
                        setter = getattr(lib, f"{pre}_set_num_threads{suf}")
                        getter = getattr(lib, f"{pre}_get_num_threads{suf}")
                    except AttributeError:
                        continue
                    setter(ctypes.c_int(n))
                    out.append(("openblas", os.path.basename(f), int(getter())))
                    break
                else:
                    continue
                break
    return out


_TPC = None


def physical_cores():
    """Number of physical cores (os.cpu_count() counts SMT siblings)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except ImportError:
        pass
    try:
        if sys.platform == "win32":
            import ctypes
            import struct
            k32 = ctypes.windll.kernel32
            size = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))     # 0 = RelationProcessorCore
            buf = ctypes.create_string_buffer(size.value)
            if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                off = n = 0
                while off < size.value:
                    off += struct.unpack_from("II", buf, off)[1]
                    n += 1
                return n
        elif sys.platform == "darwin":
            import subprocess
            return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True))
        else:
            cores, phys = set(), "0"
            with open("/proc/cpuinfo") as f:
                for ln in f:
                    if ln.startswith("physical id"):
                        phys = ln.split(":")[1].strip()
                    elif ln.startswith("core id"):
                        cores.add((phys, ln.split(":")[1].strip()))
            if cores:
                return len(cores)
    except Exception:  # noqa: BLE001
        pass
    return os.cpu_count() or 1


def pin_threads(threads):
    """Pin BLAS and the sketch/sparse thread pools of randls to the same count.
    'all' = one thread per PHYSICAL core.  (Measured on the development laptop, a hybrid
    2P+10E CPU with 12 cores / 14 logical processors: with 13 or 14 OpenBLAS threads LAPACK
    dgels is ~40x slower and SPIR 2x slower than with 12, so counting SMT siblings would
    fake a win for every randomized solver.)"""
    global _TPC
    n = physical_cores() if threads == "all" else int(threads)
    rl.SKETCH_THREADS = n
    try:
        import threadpoolctl
        _TPC = threadpoolctl.threadpool_limits(n)
        rep = [(d.get("internal_api"), os.path.basename(d.get("filepath", "")), d.get("num_threads"))
               for d in threadpoolctl.threadpool_info()]
        how = "threadpoolctl"
    except ImportError:
        rep, how = _ctypes_openblas(n), "ctypes (threadpoolctl not installed)"
    return n, how, rep


def hardware():
    cpu, ram = platform.processor() or platform.machine(), None
    try:
        if sys.platform == "win32":
            import ctypes
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(nm, ctypes.c_ulonglong) for nm in ("total", "avail", "a", "b", "c", "d", "e")]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            ram = (ms.total / 2 ** 30, ms.avail / 2 ** 30)
        elif sys.platform == "darwin":
            import subprocess
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            ram = (int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2 ** 30, None)
        else:
            with open("/proc/cpuinfo") as f:
                cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), cpu)
            ram = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, None)
    except Exception:  # noqa: BLE001  (hardware info is best effort)
        pass
    return cpu, ram


def banner(threads):
    n, how, rep = pin_threads(threads)
    cpu, ram = hardware()
    lines = ["=" * 100, "flowchart_discovery.py",
             f"  CPU      : {cpu}   ({physical_cores()} physical cores, {os.cpu_count()} logical processors)",
             f"  RAM      : " + ("unknown" if not ram else f"{ram[0]:.1f} GB total"
                                 + (f", {ram[1]:.1f} GB free" if ram[1] is not None else "")),
             f"  OS       : {platform.platform()}",
             f"  Python   : {platform.python_version()}   numpy {np.__version__}   scipy {scipy.__version__}",
             f"  THREADS  : --threads {threads}  ->  {n} BLAS thread(s) and {n} sketch/sparse thread(s)"
             f"   [set via {how}]"]
    for api, name, nt in rep:
        lines.append(f"             {api}: {name}: num_threads = {nt}")
    if not rep:
        lines.append("             (no BLAS library handle found: thread count relies on the environment variables)")
    lines.append("=" * 100)
    log("\n".join(lines))
    return dict(threads=str(threads), n_threads=n, cpu=cpu, logical=os.cpu_count(), physical=physical_cores(),
                ram_gb=None if not ram else round(ram[0], 1), numpy=np.__version__, scipy=scipy.__version__,
                blas=[list(r) for r in rep], platform=platform.platform())


# =========================================================================================
# Double-double kernels (error-free transformations) and the reference solution
# =========================================================================================
_SPLIT = 134217729.0          # 2^27 + 1 (Veltkamp)


def _split(a):
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _tree_sum(P, axis):
    """Sum P along `axis` by pairwise TwoSum.  Returns (sum, err) with sum + err equal to
    the exact sum up to O(u^2) relative to sum |P|."""
    P = np.moveaxis(P, axis, 0)
    err = np.zeros(P.shape[1:])
    while P.shape[0] > 1:
        h = P.shape[0] // 2
        s, e = _two_sum(P[0:2 * h:2], P[1:2 * h:2])
        err += e.sum(axis=0)
        P = np.concatenate([s, P[2 * h:]], axis=0) if P.shape[0] % 2 else s
    return P[0], err


def _rows(A, a, e):
    return A[a:e].toarray() if sp.issparse(A) else A[a:e]


def dd_residual(A, b, x, block=8192):
    """(hi, lo) with hi + lo = b - A x, each row's dot product evaluated as if in ~106-bit
    arithmetic (Dekker products, pairwise TwoSum accumulation)."""
    m = A.shape[0]
    xh, xl = _split(x)
    hi, lo = np.empty(m), np.empty(m)
    for a in range(0, m, block):
        e = min(a + block, m)
        Ab = _rows(A, a, e)
        Ah, Al = _split(Ab)
        P = Ab * x
        E = ((Ah * xh - P) + Ah * xl + Al * xh) + Al * xl
        s, err = _tree_sum(P, 1)
        err += E.sum(axis=1)
        t, e2 = _two_sum(b[a:e], -s)
        e2 -= err
        h = t + e2
        hi[a:e], lo[a:e] = h, e2 - (h - t)
    return hi, lo


def dd_rmatvec(A, r, block=8192):
    """A^T r in double-double, rounded to double."""
    n = A.shape[1]
    acc, acc_lo = np.zeros(n), np.zeros(n)
    for a in range(0, A.shape[0], block):
        e = min(a + block, A.shape[0])
        Ab = _rows(A, a, e)
        Ah, Al = _split(Ab)
        rb = r[a:e, None]
        rh, rl_ = _split(rb)
        P = Ab * rb
        E = ((Ah * rh - P) + Ah * rl_ + Al * rh) + Al * rl_
        s, err = _tree_sum(P, 0)
        err += E.sum(axis=0)
        acc, e2 = _two_sum(acc, s)
        acc_lo += e2 + err
    return acc + acc_lo


class Oracle:
    """Measuring instruments for one matrix A: an SVD (via QR, so U = Q Ur is never formed),
    the Karlson-Walden backward error, and reference solutions.

    The QR is taken of a column-permuted copy of A.  Reason: make_rhs makes the residual
    orthogonal to range(Q).  With Q from the unpermuted A (bit-identical to the Householder
    vectors dgels computes) the problems were tailored to the QR solver: its Q^T b contained
    no noise at all, so QR alone showed no error growth on ill-conditioned or rank-deficient
    A.  A different elimination order gives an equally accurate but independent basis."""

    def __init__(self, A):
        self.A = A
        m, n = A.shape
        perm = np.random.default_rng(271828).permutation(n)
        Ad = A[:, perm].toarray(order="F") if sp.issparse(A) else np.asfortranarray(A[:, perm])
        self.Q, R = sla.qr(Ad, mode="economic", overwrite_a=True, check_finite=False)
        del Ad
        self.Ur, self.s, Vp = np.linalg.svd(R)
        self.Vt = np.empty_like(Vp)
        self.Vt[:, perm] = Vp
        self.normF = float(np.linalg.norm(self.s))
        self.rank = int(np.sum(self.s > n * EPS * self.s[0]))
        self.kappa = float(self.s[0] / self.s[-1]) if self.s[-1] > 0 else np.inf
        self.well_posed = self.rank == n and self.kappa * U < 1e-3

    def ut(self, R):
        """U^T R for the thin SVD A = U diag(s) V^T."""
        return self.Ur.T @ (self.Q.T @ R)

    def project_out(self, N):
        """N minus its component in range(A) (twice, for orthogonality to rounding)."""
        for _ in range(2):
            N = N - self.Q @ (self.Q.T @ N)
        return N

    def tsvd_solve(self, B):
        r = self.rank
        c = self.ut(B)
        return self.Vt[:r].T @ (c[:r] / (self.s[:r] if c.ndim == 1 else self.s[:r, None]))

    def dd_refine(self, b, maxit=14):
        """Exact LS solution of the stored (A, b) to a few u: Bjorck refinement of the
        augmented system, residuals in double-double, corrections from the SVD."""
        A, s, Vt = self.A, self.s, self.Vt
        x = Vt.T @ (self.ut(b) / s)
        r = b - A @ x
        prev, ok = np.inf, False
        for it in range(maxit):
            dh, dl = dd_residual(A, b, x)
            f = (dh - r) + dl
            g = -dd_rmatvec(A, r)
            h = self.ut(f) - (Vt @ g) / s
            dx = Vt.T @ (h / s)
            x = x + dx
            r = r + (f - self.Q @ (self.Ur @ h))
            nd = np.linalg.norm(dx) / np.linalg.norm(x)
            if not np.isfinite(nd):
                break
            if nd <= 8 * U:
                ok = True
                break
            if it >= 2 and nd > 0.5 * prev:          # stagnated: accept only near u
                ok = nd <= 1e-13
                break
            prev = nd
        return x, r, ok


class Ref:
    """Reference data for one right-hand-side block B."""

    def __init__(self, orc, B, Xplant, n_fe=N_FE_COLS):
        k = B.shape[1]
        self.kind = "tsvd"
        pn = np.linalg.norm(Xplant, axis=0)
        if orc.well_posed:
            cols = list(range(min(k, n_fe)))
            sol = [orc.dd_refine(B[:, j]) for j in cols]
            if all(o[2] for o in sol):
                self.kind, self.cols = "dd", cols
                self.x = {j: o[0] for j, o in zip(cols, sol)}
                self.rnorm = {j: float(np.linalg.norm(o[1])) for j, o in zip(cols, sol)}
                amp = max(1.0, max(np.linalg.norm(self.x[j]) / pn[j] for j in cols))
                self.xnorm = pn * amp
                for j in cols:
                    self.xnorm[j] = np.linalg.norm(self.x[j])
        if self.kind == "tsvd":
            Xr = orc.tsvd_solve(B)
            rn = np.linalg.norm(B - orc.A @ Xr, axis=0)
            self.cols = list(range(k))
            self.x = {j: Xr[:, j] for j in self.cols}
            self.rnorm = {j: float(rn[j]) for j in self.cols}
            self.xnorm = np.linalg.norm(Xr, axis=0)
        bn = np.linalg.norm(B, axis=0)
        self.rstar_rel = float(max(self.rnorm[j] / bn[j] for j in self.cols))

    def sub(self, k):
        r = object.__new__(Ref)
        r.kind, r.cols = self.kind, [j for j in self.cols if j < k]
        r.x, r.rnorm, r.xnorm, r.rstar_rel = self.x, self.rnorm, self.xnorm[:k], self.rstar_rel
        return r


def evaluate(orc, B, X, ref):
    """All accuracy metrics of X (n x k) for the block B (m x k)."""
    bad = dict(FE=np.inf, RS=np.inf, BE=np.inf, rho=np.inf, rho_col=np.inf, xratio=np.inf, finite=False)
    if X is None:
        return bad
    X = np.reshape(X, (orc.A.shape[1], -1))
    if not np.all(np.isfinite(X)):
        return bad
    A, nF = orc.A, orc.normF
    with np.errstate(all="ignore"):
        R = B - A @ X
        G = A.T @ R
        xn, rn, gn = (np.linalg.norm(Z, axis=0) for Z in (X, R, G))
        rho = float(np.linalg.norm(G) / (nF * (nF * np.linalg.norm(X) + np.linalg.norm(R))))
        rho_col = float(np.max(gn / (nF * (nF * xn + rn))))
        W = orc.ut(R)
        phi = rn / xn
        s = orc.s[:, None]
        be = float(np.max(np.linalg.norm(s / np.sqrt(s * s + phi * phi) * W, axis=0) / xn / nF))
        fe, rs = 0.0, -np.inf
        for j in ref.cols:
            dx = X[:, j] - ref.x[j]
            fe = max(fe, float(np.linalg.norm(dx) / np.linalg.norm(ref.x[j])))
            if ref.kind == "dd":                 # no cancellation: ||r||^2 = ||r*||^2 + ||A dx||^2
                t = np.linalg.norm(A @ dx) / ref.rnorm[j]
                rs = max(rs, float(t * t / (1.0 + np.sqrt(1.0 + t * t))))
            else:                                # signed: < 0 means "fits the noise directions"
                rs = max(rs, float((rn[j] - ref.rnorm[j]) / ref.rnorm[j]))
        xratio = float(np.max(xn / ref.xnorm))
    out = dict(FE=fe, RS=rs, BE=be, rho=rho, rho_col=rho_col, xratio=xratio, finite=True)
    return {k: (v if isinstance(v, bool) or np.isfinite(v) else np.inf) for k, v in out.items()}


# =========================================================================================
# Test problems
# =========================================================================================
def dense_matrix(m, n, cond, coherent=False, rank=None, seed=0):
    """A = U diag(sigma) V^T, sigma log-spaced from 1 to 1/cond (column-major).
    coherent: n rows carry almost all the leverage.  rank: sigma[rank:] = 0."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((m, n))
    if coherent:
        G *= 1e-6
        G[:n, :n] += np.eye(n)
    Uq = sla.qr(G, mode="economic", overwrite_a=True, check_finite=False)[0]
    del G
    V = np.linalg.qr(rng.standard_normal((n, n)))[0]
    s = np.logspace(0, -np.log10(cond), n)
    if rank is not None:
        s[rank:] = 0.0
    Uq *= s
    return np.asfortranarray(Uq @ V.T)


def sparse_matrix(m, n, density, cond, rank=None, seed=0):
    """Random sparse A (CSR): density*m*n normal entries at uniformly random positions,
    columns scaled by a shuffled logspace(0, -log10(cond)).  density >= 1 returns a dense
    Gaussian matrix with the same column scaling.  rank=r: the last n-r columns are sparse
    combinations of the first r (rank deficient up to rounding)."""
    rng = np.random.default_rng(seed)
    d = np.logspace(0, -np.log10(cond), n)
    rng.shuffle(d)
    if density >= 1:
        return np.asfortranarray(rng.standard_normal((m, n)) * d)
    nnz = int(round(density * m * n))
    A = sp.csr_matrix((rng.standard_normal(nnz), (rng.integers(0, m, nnz), rng.integers(0, n, nnz))),
                      shape=(m, n))
    A = (A @ sp.diags(d)).tocsr()
    if rank is not None and rank < n:
        j = n - rank
        C = sp.csr_matrix((rng.standard_normal(2 * j), (rng.integers(0, rank, 2 * j), np.repeat(np.arange(j), 2))),
                          shape=(rank, j))
        A = sp.hstack([A[:, :rank], A[:, :rank] @ C]).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def make_rhs(orc, rho, k, seed=0):
    """B = A X + R with R orthogonal to range(A) and ||r_j|| / ||b_j|| = rho, X unit columns
    (in the row space of A when A is rank deficient)."""
    rng = np.random.default_rng(seed)
    m, n = orc.A.shape
    X = rng.standard_normal((n, k))
    if orc.rank < n:
        P = orc.Vt[:orc.rank]
        X = P.T @ (P @ X)
    X /= np.linalg.norm(X, axis=0)
    AX = orc.A @ X
    N = orc.project_out(rng.standard_normal((m, k)))
    N *= (np.linalg.norm(AX, axis=0) * rho / np.sqrt(1.0 - rho * rho)) / np.linalg.norm(N, axis=0)
    return AX + N, X


def step0_diag(A, B, zeta, gamma=STEP0_GAMMA, seed=0):
    """Step 0 of the flowchart: kappa_hat = cond(R) of the sketch, r_hat = ||B - A X0|| / ||B||."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            out = rl.sketch_and_factor(A, B, int(np.ceil(gamma * A.shape[1])), zeta, seed=seed, warn=False)
            kh = float(np.linalg.cond(out["R"]))
            rh = float(np.linalg.norm(B - A @ out["x0"]) / np.linalg.norm(B))
        except Exception:  # noqa: BLE001
            kh, rh = np.inf, np.inf
    return (kh if np.isfinite(kh) else np.inf), (rh if np.isfinite(rh) else np.inf)


# =========================================================================================
# Solvers and the runner
# =========================================================================================
VAR = collections.namedtuple("VAR", "name family gamma zeta fn")


def variants(zeta, spir=(3, 6, 12), ism=(4, 20), sas=(4,), cq=1.25, qr=True):
    """The five solvers.  The sketch-size parameter gamma (d = gamma n) is not fixed by the
    flowchart, so the iterative families are run at several gammas; a family's time in a
    cell is that of its fastest passing variant."""
    out = []
    if qr:
        out.append(VAR("QR", "QR", None, None, lambda A, b, s: rl.qr_lstsq(A, b)))
    for g in sas:
        out.append(VAR(f"SAS(g={g:g})", "SAS", g, zeta,
                       lambda A, b, s, g=g: rl.sas(A, b, gamma=g, zeta=zeta, seed=s)))
    for g in ism:
        out.append(VAR(f"IS-Mom(g={g:g})", "IS-Momentum", g, zeta,
                       lambda A, b, s, g=g: rl.iterative_sketch(A, b, gamma=g, zeta=zeta, seed=s)))
    for g in spir:
        out.append(VAR(f"SPIR(g={g:g})", "SPIR", g, zeta,
                       lambda A, b, s, g=g: rl.spir(A, b, gamma=g, zeta=zeta, seed=s)))
    if cq:
        out.append(VAR(f"CQRRPT-LS(g={cq:g})", "CQRRPT-LS", cq, zeta,
                       lambda A, b, s: rl.cqrrpt_lstsq(A, b, gamma=cq, zeta=zeta, seed=s)))
    return out


def timed_call(fn, A, b, seed):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        try:
            x, info = fn(A, b, seed)
            status = "ok"
        except Exception as e:  # noqa: BLE001  (a solver that raises has failed the case)
            x, info, status = None, {}, f"error:{type(e).__name__}"
        t = time.perf_counter() - t0
    return t, x, info, status


def flags(met, qr_fe):
    b = bool(met["finite"] and met["BE"] <= BE_PASS and met["xratio"] <= BLOWUP)
    f = bool(met["finite"] and qr_fe is not None and met["FE"] <= FE_FACTOR * max(qr_fe, U))
    return b, f


def run_case(exp, case, A, B, orc, ref, vs, extra=None, reps=3, seed0=0, qr_fe=None, zeta_diag=8,
             diag=None):
    """Run every variant on (A, B).  Protocol: one warm-up call per variant; a variant slower
    than LONG_S is timed by that single call, the others are then timed `reps` times
    (round-robin over the variants, a new sketch seed each time; 7 times if under FAST_S).
    time = median; accuracy = worst over the timed runs."""
    m, n = A.shape
    k = B.shape[1]
    b = B[:, 0] if k == 1 else B
    if diag is None:
        diag = step0_diag(A, B, zeta_diag, seed=seed0 + 99)
    res = {v.name: dict(t=[], met=[], info={}, status="ok") for v in vs}
    again = []
    for v in vs:
        t, x, info, status = timed_call(v.fn, A, b, seed0)
        r = res[v.name]
        r["status"], r["info"] = status, info
        if status != "ok":
            continue
        if t > LONG_S:
            r["t"].append(t)
            r["met"].append(evaluate(orc, B, x, ref))
        else:
            again.append((v, 7 if t < FAST_S else reps))
        del x
    for i in range(max([c for _, c in again], default=0)):
        for v, c in again:
            if i >= c:
                continue
            t, x, info, status = timed_call(v.fn, A, b, seed0 + 1 + i)
            r = res[v.name]
            if status != "ok":
                r["status"] = status
                continue
            r["t"].append(t)
            r["met"].append(evaluate(orc, B, x, ref))
            r["info"] = info
            del x
    if qr_fe is None and "QR" in res and res["QR"]["met"]:
        qr_fe = max(mm["FE"] for mm in res["QR"]["met"])
    rows = []
    for v in vs:
        r = res[v.name]
        row = dict(exp=exp, case=case, kind="sparse" if sp.issparse(A) else "dense", m=m, n=n, k=k,
                   density=(A.nnz / (m * n) if sp.issparse(A) else 1.0), kappa_true=orc.kappa,
                   rstar_rel=ref.rstar_rel, kappa_hat=diag[0], rhat_rel=diag[1],
                   variant=v.name, family=v.family, gamma=v.gamma, zeta=v.zeta, status=r["status"],
                   nrep=len(r["t"]), ref_kind=ref.kind, QR_FE=qr_fe)
        if r["status"] == "ok" and r["t"]:
            met = {key: max(mm[key] for mm in r["met"]) for key in ("FE", "RS", "BE", "rho", "rho_col", "xratio")}
            met["finite"] = all(mm["finite"] for mm in r["met"])
            bs, fs = flags(met, qr_fe)
            row.update(time_ms=1e3 * float(np.median(r["t"])), time_min_ms=1e3 * min(r["t"]), **met,
                       rho_over_u=met["rho"] / U, bstable=bs, fstable=fs)
        else:
            row.update(time_ms=np.nan, time_min_ms=np.nan, FE=np.inf, RS=np.inf, BE=np.inf, rho=np.inf,
                       rho_col=np.inf, xratio=np.inf, finite=False, rho_over_u=np.inf, bstable=False,
                       fstable=False)
        row.update(iters=r["info"].get("iters"), rank=r["info"].get("rank"), d=r["info"].get("d"))
        row.update(extra or {})
        rows.append(row)
    return rows


def fam_best(rows, flag="bstable", families=None):
    """{family: (time_ms, variant)}: fastest variant per family among rows passing `flag`."""
    out = {}
    for r in rows:
        if families and r["family"] not in families:
            continue
        t = r.get("time_ms")
        if r.get(flag) and t is not None and np.isfinite(t):
            if r["family"] not in out or t < out[r["family"]][0]:
                out[r["family"]] = (t, r["variant"])
    return out


def winner(rows, flag="bstable", families=None):
    fb = fam_best(rows, flag, families)
    if not fb:
        return None, np.nan, None
    f = min(fb, key=lambda z: fb[z][0])
    return f, fb[f][0], fb[f][1]


def line(label, rows):
    fb = {f: [r for r in rows if r["family"] == f] for f in FAMILIES}
    parts = []
    for f, rs in fb.items():
        ok = [r for r in rs if np.isfinite(r["time_ms"])]
        if not ok:
            if rs:
                parts.append(f"{f} fail")
            continue
        okb = [r for r in ok if r["bstable"]]
        r = min(okb or ok, key=lambda z: z["time_ms"])
        mark = "" if r["bstable"] else ("(fwd)" if r["fstable"] else "(x)")
        parts.append(f"{f} {r['time_ms']:.4g}{mark}")
    w = winner(rows)
    log(f"  {label:<34} " + " | ".join(parts) + f"  => {w[2] or 'none'}")


# =========================================================================================
# CSV helpers
# =========================================================================================
def save_csv(out, name, rows):
    if not rows:
        return None
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + ".csv")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def _conv(v):
    if v == "" or v is None or v == "None":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() and "inf" not in v.lower() else f


def load_csv(out, name):
    path = os.path.join(out, name + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [{k: _conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def by(rows, *keys):
    out = collections.OrderedDict()
    for r in rows:
        out.setdefault(tuple(r.get(k) for k in keys) if len(keys) > 1 else r.get(keys[0]), []).append(r)
    return out


# =========================================================================================
# Experiment 3: Step 0 -- coherence vs zeta, and the diagnostics kappa_hat / r_hat
# =========================================================================================
def sas_rs_theory(d, n):
    """Gaussian sketch: E ||r||^2 = (1 + n/(d-n-1)) ||r*||^2."""
    return np.sqrt(1.0 + n / max(d - n - 1.0, 1e-9)) - 1.0


def exp3(cfg):
    q, out = cfg.quick, cfg.out
    m, n = (10_000, 50) if q else (50_000, 100)
    zetas, nseed = (1, 2, 4, 8), (4 if q else 20)
    log(f"\nEXP 3a  coherence stress test: {m} x {n}, kappa = 1e6, ||r*||/||b|| = 1e-3, zeta in {zetas},"
        f" {nseed} sketch seeds per cell")
    runs, agg, dist = [], [], []
    for coh in (True, False):
        name = "coherent" if coh else "incoherent"
        A = dense_matrix(m, n, 1e6, coherent=coh, seed=31)
        orc = Oracle(A)
        B, X = make_rhs(orc, 1e-3, 1, seed=32)
        ref = Ref(orc, B, X)
        lev = float(np.max(np.sum(orc.Q ** 2, axis=1)))
        t, x, _, _ = timed_call(lambda A_, b_, s_: rl.qr_lstsq(A_, b_), A, B[:, 0], 0)
        qr_fe = evaluate(orc, B, x, ref)["FE"]
        log(f"  {name} A: max leverage {lev:.3f} (uniform = n/m = {n / m:.4f}); reference = {ref.kind};"
            f" QR: FE {qr_fe:.1e}, {1e3 * t:.0f} ms")
        log(f"    {'variant':<20}" + "".join(f"{'zeta=%d' % z:>26}" for z in zetas) + "    (fails/seeds, worst BE, median ms)")
        table = collections.OrderedDict()
        for z in zetas:
            for v in variants(z, spir=(3, 12), ism=(4, 20), qr=False):
                rr = []
                for sd in range(nseed):
                    t, x, info, status = timed_call(v.fn, A, B[:, 0], 1000 + sd)
                    met = evaluate(orc, B, x, ref)
                    bs, fs = flags(met, qr_fe)
                    d = info.get("d", 0)
                    if v.family == "SAS":
                        acc = met["finite"] and met["RS"] <= 4 * sas_rs_theory(d, n)
                    elif v.family == "IS-Momentum":      # forward stability is all it promises
                        acc = fs or bs
                    elif v.family == "CQRRPT-LS":
                        acc = bs and info.get("rank") == n
                    else:
                        acc = bs
                    rr.append(dict(exp="3a", case=f"{name} zeta={z}", kind="dense", m=m, n=n, k=1, density=1.0,
                                   kappa_true=orc.kappa, rstar_rel=ref.rstar_rel, coherent=coh, matrix=name,
                                   variant=v.name, family=v.family, gamma=v.gamma, zeta=z, seed=sd, status=status,
                                   time_ms=1e3 * t, **met, rho_over_u=met["rho"] / U, bstable=bs, fstable=fs,
                                   accept=bool(acc), QR_FE=qr_fe, iters=info.get("iters"), rank=info.get("rank"),
                                   d=d, ref_kind=ref.kind, nrep=1))
                runs += rr
                a = dict(matrix=name, zeta=z, variant=v.name, family=v.family, gamma=v.gamma, seeds=nseed,
                         n_fail=sum(not r["accept"] for r in rr), time_ms=float(np.median([r["time_ms"] for r in rr])),
                         BE_max=max(r["BE"] for r in rr), FE_max=max(r["FE"] for r in rr),
                         RS_max=max(r["RS"] for r in rr), rho_over_u_max=max(r["rho_over_u"] for r in rr),
                         rank_min=min((r["rank"] for r in rr if r["rank"] is not None), default=None),
                         iters_max=max((r["iters"] for r in rr if r["iters"] is not None), default=None))
                agg.append(a)
                table.setdefault(v.name, []).append(a)
            # Step 0 itself: is kappa_hat still inside the Fact-1 interval (eta = 1/sqrt(gamma))?
            eta = 1 / np.sqrt(STEP0_GAMMA)
            kr = [step0_diag(A, B, z, seed=1000 + sd)[0] / orc.kappa for sd in range(nseed)]
            a = dict(matrix=name, zeta=z, variant=f"Step0-kappa_hat(g={STEP0_GAMMA:g})", family="Step0",
                     gamma=STEP0_GAMMA, seeds=nseed,
                     n_fail=sum(not ((1 - eta) / (1 + eta) <= x <= (1 + eta) / (1 - eta)) for x in kr),
                     time_ms=np.nan, BE_max=np.nan, kappa_ratio_min=min(kr), kappa_ratio_max=max(kr))
            agg.append(a)
            table.setdefault(a["variant"], []).append(a)
        for vn, cells in table.items():
            log(f"    {vn:<20}" + "".join(
                f"{'%d/%d  %.0e  %.0f' % (c['n_fail'], c['seeds'], c['BE_max'], c['time_ms']):>26}" for c in cells))
        # subspace-embedding distortion of the sketch on range(A): max |1 - sigma(S Q)|
        for z in zetas:
            for g in (1.25, 3, 4, 12, 20):
                d = int(np.ceil(g * n))
                dd = []
                for sd in range(3 if q else 5):
                    sv = np.linalg.svd(rl.sparse_sign(d, m, z, seed=500 + sd) @ orc.Q, compute_uv=False)
                    dd.append(float(max(sv[0] - 1, 1 - sv[-1])))
                dist.append(dict(matrix=name, zeta=z, gamma=g, d=d, distortion_median=float(np.median(dd)),
                                 distortion_max=float(max(dd)), gaussian_theory=float(np.sqrt(n / d))))
        del A, orc
    save_csv(out, "exp3_runs", runs)
    save_csv(out, "exp3a_coherence", agg)
    save_csv(out, "exp3a_distortion", dist)

    # ---- (b) diagnostic accuracy ----
    log("\nEXP 3b  Step-0 diagnostics: kappa_hat = cond(R) and r_hat/||B|| (from the SAS warm start X0)"
        " vs the truth")
    zeta = zeta_from(agg)["overall"]
    kappas, rhos, gammas = (1e1, 1e4, 1e8, 1e12), (1e-8, 1e-3, 0.5), (3, 6, 12)
    shapes = [("dense", (10_000, 50) if q else (50_000, 100)), ("sparse 1%", (20_000, 100) if q else (100_000, 300))]
    rows = []
    log(f"  zeta = {zeta}; 5 sketch seeds; ratio = estimate / truth, shown as [min, max] over seeds")
    log(f"  {'matrix':<11}{'kappa':>8}{'r*/b':>8}" + "".join(
        f"{'kh/k g=%g' % g:>19}{'rh/r* g=%g' % g:>19}" for g in gammas))
    for kind, (m, n) in shapes:
        for kap in kappas:
            A = dense_matrix(m, n, kap, seed=41) if kind == "dense" else sparse_matrix(m, n, 0.01, kap, seed=41)
            orc = Oracle(A)
            for rho in rhos:
                B, X = make_rhs(orc, rho, 1, seed=42)
                ref = Ref(orc, B, X)
                txt = f"  {kind:<11}{kap:8.0e}{rho:8.0e}"
                for g in gammas:
                    est = [step0_diag(A, B, zeta, gamma=g, seed=700 + sd) for sd in range(5)]
                    kr = [e[0] / orc.kappa for e in est]
                    rr = [e[1] / ref.rstar_rel for e in est]
                    rows.append(dict(matrix=kind, m=m, n=n, kappa=kap, rho_rel=rho, gamma=g, zeta=zeta,
                                     kappa_true=orc.kappa, rstar_rel=ref.rstar_rel, ref_kind=ref.kind,
                                     kappa_hat_min=min(e[0] for e in est), kappa_hat_max=max(e[0] for e in est),
                                     rhat_min=min(e[1] for e in est), rhat_max=max(e[1] for e in est),
                                     kappa_ratio_min=min(kr), kappa_ratio_max=max(kr),
                                     r_ratio_min=min(rr), r_ratio_max=max(rr)))
                    txt += f"{'[%.2f, %.2f]' % (min(kr), max(kr)):>19}{'[%.3g, %.3g]' % (min(rr), max(rr)):>19}"
                log(txt)
            del A, orc
    save_csv(out, "exp3b_diagnostics", rows)


def zeta_from(agg):
    """Per variant: the smallest zeta with no failure at it or at any larger tested zeta
    (on both matrices).  overall = max over the variants that are safe at some zeta."""
    per = {}
    for vn, rs in by(agg, "variant").items():
        zs = sorted({r["zeta"] for r in rs})
        fail = {z: sum(r["n_fail"] for r in rs if r["zeta"] == z) for z in zs}
        safe = None
        for z in reversed(zs):
            if fail[z] == 0:
                safe = z
            else:
                break
        per[vn] = safe
    ok = [z for z in per.values() if z is not None]
    return dict(per=per, overall=int(max(ok)) if ok else 8)


def get_zeta(cfg):
    agg = load_csv(cfg.out, "exp3a_coherence")
    if cfg.zeta:
        return cfg.zeta
    if agg:
        return zeta_from(agg)["overall"]
    log("  (no Exp. 3 results in the output folder: using zeta = 8)")
    return 8


# =========================================================================================
# Experiment 1: N1 / Leaf 1
# =========================================================================================
def exp1(cfg):
    q, zeta = cfg.quick, get_zeta(cfg)
    ratios = (2, 4, 10, 50, 500)
    ns = (20, 50, 100) if q else (20, 50, 80, 100, 200, 500)
    mmax = 20_000 if q else 200_000
    log(f"\nEXP 1  N1 / Leaf 1: dense full-rank grid, kappa = 1e4, ||r*||/||b|| = 1e-3, zeta = {zeta},"
        f" m <= {mmax}")
    rows = []
    for n in ns:
        for ratio in ratios:
            m = ratio * n
            if m > mmax:
                continue
            A = dense_matrix(m, n, 1e4, seed=1000 + n + ratio)
            orc = Oracle(A)
            B, X = make_rhs(orc, 1e-3, 1, seed=11)
            rs = run_case("1", f"m/n={ratio} n={n}", A, B, orc, Ref(orc, B, X), variants(zeta),
                          dict(ratio=ratio, kappa=1e4, rho_rel=1e-3), cfg.reps, seed0=100 * n + ratio,
                          zeta_diag=zeta)
            rows += rs
            line(f"m/n={ratio:<4} n={n:<4} ({m}x{n})", rs)
            del A, orc
    save_csv(cfg.out, "exp1_runs", rows)


# =========================================================================================
# Experiment 2: N2 / Leaf 2
# =========================================================================================
def exp2(cfg):
    q, zeta = cfg.quick, get_zeta(cfg)
    tols = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001)
    shapes = [(20_000, 100, "main")] if q else [(100_000, 200, "main"), (50_000, 200, "aux"), (200_000, 100, "aux")]
    log(f"\nEXP 2  N2 / Leaf 2: SAS with d = ceil((1 + 1/tol) n) vs the fastest exact solver;"
        f" kappa = 1e4, ||r*||/||b|| = 0.1, zeta = {zeta}")
    rows = []
    for m, n, role in shapes:
        A = dense_matrix(m, n, 1e4, seed=2000 + n)
        orc = Oracle(A)
        B, X = make_rhs(orc, 0.1, 1, seed=21)
        ref = Ref(orc, B, X)
        ex = run_case("2", f"{m}x{n} exact", A, B, orc, ref, variants(zeta, sas=()),
                      dict(role=role, kappa=1e4, rho_rel=0.1), cfg.reps, seed0=200 + n, zeta_diag=zeta)
        rows += ex
        fw, tw, vw = winner(ex)
        qr_fe = ex[0]["QR_FE"]
        log(f"  {m} x {n} ({role}): fastest backward-stable exact solver = {vw} at {tw:.1f} ms")
        log(f"    {'tol':>7}{'d':>9}{'m/d':>8}{'SAS ms':>10}{'RS':>10}{'FE':>10}{'SAS/exact':>11}  verdict")
        for tol in tols:
            d = int(np.ceil((1 + 1 / tol) * n))
            v = VAR(f"SAS(tol={tol:g})", "SAS", d / n, zeta,
                    lambda A_, b_, s_, d=d: rl.sas(A_, b_, gamma=d / n, zeta=zeta, seed=s_))
            r = run_case("2", f"{m}x{n} tol={tol:g}", A, B, orc, ref, [v],
                         dict(role=role, kappa=1e4, rho_rel=0.1, tol=tol, d_sas=d, m_over_d=m / d,
                              t_exact_ms=tw, exact_winner=vw), cfg.reps, seed0=300 + n, qr_fe=qr_fe,
                         zeta_diag=zeta, diag=(ex[0]["kappa_hat"], ex[0]["rhat_rel"]))[0]
            r["rs_ok"] = bool(r["RS"] <= tol)
            r["sas_wins"] = bool(r["rs_ok"] and r["time_ms"] < tw)
            rows.append(r)
            log(f"    {tol:7g}{d:9d}{m / d:8.2f}{r['time_ms']:10.1f}{r['RS']:10.1e}{r['FE']:10.1e}"
                f"{r['time_ms'] / tw:11.2f}  {'SAS wins' if r['sas_wins'] else ('RS > tol' if not r['rs_ok'] else 'exact wins')}")
        del A, orc
    save_csv(cfg.out, "exp2_runs", rows)


# =========================================================================================
# Experiment 4: N3 / Leaf 3
# =========================================================================================
def exp4(cfg):
    q, zeta = cfg.quick, get_zeta(cfg)
    m, n, rk = (10_000, 80, 60) if q else (50_000, 200, 150)
    kappas = (1e8, 1e10, 1e12, 1e13, 1e14, 1e15, 1e16)
    rhos = (1e-10, 1e-6, 1e-3)
    log(f"\nEXP 4  N3 / Leaf 3: {m} x {n}, zeta = {zeta}; kappa sweep + true rank {rk};"
        f" ||r*||/||b|| in {rhos} (the prompt fixes none; 1e-6 is the main one)")
    cases = [(f"dense kappa={kp:.0e}", lambda kp=kp: dense_matrix(m, n, kp, seed=4000), kp, None) for kp in kappas]
    cases.append((f"dense rank {rk}", lambda: dense_matrix(m, n, 1e4, rank=rk, seed=4001), 1e4, rk))
    cases.append((f"sparse 1% rank {rk}", lambda: sparse_matrix(m, n, 0.01, 1e4, rank=rk, seed=4002), 1e4, rk))
    rows = []
    log(f"  {'case':<32}{'kh*u':>9}  per solver: RS / ||x||/||x_ref|| / BE / rho/u / ms   [B = backward-stable pass]")
    for name, build, kp, rank in cases:
        A = build()
        orc = Oracle(A)
        for rho in rhos:
            B, X = make_rhs(orc, rho, 1, seed=44)
            cname = f"{name} rho={rho:.0e}"
            rs = run_case("4", cname, A, B, orc, Ref(orc, B, X), variants(zeta),
                          dict(kappa=kp, rho_rel=rho, true_rank=rank if rank else n, oracle_rank=orc.rank,
                               matrix=name), cfg.reps, seed0=400, zeta_diag=zeta)
            rows += rs
            log(f"  {cname:<32}{rs[0]['kappa_hat'] * U:9.1e}  (reference: {rs[0]['ref_kind']}, numerical rank {orc.rank})")
            for r in rs:
                log(f"      {r['variant']:<20}{r['RS']:10.1e}{r['xratio']:10.1e}{r['BE']:10.1e}{r['rho_over_u']:10.1e}"
                    f"{r['time_ms']:9.1f}  {'B' if r['bstable'] else '-'}"
                    + (f"  rank={r['rank']}" if r['rank'] is not None else "")
                    + (f"  iters={r['iters']}" if r['iters'] else "") + ("" if r['status'] == 'ok' else f"  {r['status']}"))
        del A, orc
    save_csv(cfg.out, "exp4_runs", rows)


# =========================================================================================
# Experiment 5: N4 / Leaf 4
# =========================================================================================
def exp5(cfg):
    q, zeta = cfg.quick, get_zeta(cfg)
    m, n = (20_000, 100) if q else (100_000, 300)
    dens = (0.001, 0.01, 0.1, 1.0) if q else (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.0)
    ks = (1, 10) if q else (1, 5, 10, 25, 50)
    log(f"\nEXP 5  N4 / Leaf 4: {m} x {n}, kappa = 1e4, ||r*||/||b|| = 1e-3, zeta = {zeta};"
        f" density x #RHS, SPIR gamma in (3, 6, 12)")
    rows = []
    for dn in dens:
        A = sparse_matrix(m, n, dn, 1e4, seed=5000)
        orc = Oracle(A)
        B, X = make_rhs(orc, 1e-3, max(ks), seed=55)
        ref = Ref(orc, B, X)
        for k in ks:
            rs = run_case("5", f"density={dn:g} k={k}", A, B[:, :k], orc, ref.sub(k), variants(zeta),
                          dict(density_nominal=dn, kappa=1e4, rho_rel=1e-3, dk=dn * k), cfg.reps,
                          seed0=500 + k, zeta_diag=zeta)
            rows += rs
            line(f"density={dn:<7.3%} k={k:<3}", rs)
            save_csv(cfg.out, "exp5_runs", rows)
        del A, orc, B, ref
    save_csv(cfg.out, "exp5_runs", rows)


# =========================================================================================
# Experiment 6: N5 / Leaves 5-6
# =========================================================================================
def exp6(cfg):
    q, zeta = cfg.quick, get_zeta(cfg)
    kappas, rhos = (1e1, 1e4, 1e8, 1e10), (1e-10, 1e-6, 1e-3, 0.5)
    ks = (1, 10) if q else (1, 10, 50)
    shapes = [("sparse", (20_000, 100) if q else (100_000, 300)), ("dense", (20_000, 100) if q else (100_000, 200))]
    log(f"\nEXP 6  N5 / Leaves 5-6: kappa x ||r*||/||b|| x k, zeta = {zeta};"
        f" sparse = 1% nonzeros.  P = kappa_hat * r_hat/||B|| (Step 0, d = {STEP0_GAMMA:g}n)")
    rows = []
    for kind, (m, n) in shapes:
        for kap in kappas:
            A = sparse_matrix(m, n, 0.01, kap, seed=6000) if kind == "sparse" else dense_matrix(m, n, kap, seed=6001)
            orc = Oracle(A)
            for rho in rhos:
                B, X = make_rhs(orc, rho, max(ks), seed=66)
                ref = Ref(orc, B, X)
                for k in ks:
                    rs = run_case("6", f"{kind} kappa={kap:.0e} rho={rho:.0e} k={k}", A, B[:, :k], orc,
                                  ref.sub(k), variants(zeta), dict(kappa=kap, rho_rel=rho), cfg.reps,
                                  seed0=600 + k, zeta_diag=zeta)
                    for r in rs:
                        r["P"] = r["kappa_hat"] * r["rhat_rel"]
                    rows += rs
                    line(f"{kind[:2]} k={kap:.0e} r={rho:.0e} k={k:<2} P={rs[0]['P']:.0e}", rs)
                save_csv(cfg.out, "exp6_runs", rows)
                del B, ref
            del A, orc
    save_csv(cfg.out, "exp6_runs", rows)


# =========================================================================================
# Summary: thresholds, leaf winners, certificate (Exp. 7)
# =========================================================================================
def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    if not np.isfinite(x):
        return "inf (never)"
    return f"{x:.{nd}g}"


def _gm(a, b):
    return float(np.sqrt(a * b))


def _crossing(xs, ratios):
    """x where ratio (= t_direct / t_other, > 1 means 'other' is faster) crosses 1, by
    log-log interpolation between the last point above 1 and the first point at or below 1."""
    for i in range(1, len(xs)):
        r0, r1 = ratios[i - 1], ratios[i]
        if np.isfinite(r0) and np.isfinite(r1) and r0 > 1 >= r1:
            w = np.log(r0) / (np.log(r0) - np.log(r1))
            return float(np.exp(np.log(xs[i - 1]) + w * (np.log(xs[i]) - np.log(xs[i - 1]))))
    return None


def _separate(vals_pass, vals_fail):
    """Safe cutoff c for the rule 'reject iff value >= c': every failure is rejected.
    c = geometric mean of (largest pass below the smallest failure, smallest failure).
    Returns (cutoff, number of passes rejected needlessly, (that pass, that failure))."""
    vp, vf = sorted(vals_pass), sorted(vals_fail)
    if not vf:
        return np.inf, 0, (max(vp) if vp else None, None)
    lo = [v for v in vp if v < vf[0]]
    if not lo:
        return vf[0], len(vp), (None, vf[0])
    c = _gm(max(lo), vf[0]) if max(lo) > 0 else vf[0]
    return c, sum(v >= c for v in vp), (max(lo), vf[0])


def leaf_stats(cases, hypothesis):
    """cases: list of row-lists (one per test case routed to the leaf)."""
    out = dict(n_cases=len(cases), hypothesis=hypothesis)
    for flag in ("bstable", "fstable"):
        wins = collections.Counter()
        slow = collections.defaultdict(list)
        npass = collections.Counter()
        for rs in cases:
            fb = fam_best(rs, flag)
            if not fb:
                continue
            tb = min(v[0] for v in fb.values())
            wins[min(fb, key=lambda z: fb[z][0])] += 1
            for f, (t, _) in fb.items():
                slow[f].append(t / tb)
                npass[f] += 1
        gms = {f: float(np.exp(np.mean(np.log(slow[f])))) for f in slow}
        pick = max(wins, key=lambda f: (wins[f], -gms[f])) if wins else None
        out[flag] = dict(winner=pick, wins=dict(wins), passes=dict(npass), geo_slowdown=gms,
                         reliable=bool(pick) and npass[pick] == len(cases))
    return out


def summarize(cfg, hw=None):
    out = cfg.out
    R = {e: load_csv(out, f"exp{e}_runs") for e in "123456"}
    agg3, dist3, diag3 = (load_csv(out, nm) for nm in ("exp3a_coherence", "exp3a_distortion", "exp3b_diagnostics"))
    T = dict(hardware=hw or {})
    lines = []

    def P(s=""):
        lines.append(s)
        log(s)

    P("\n" + "=" * 100)
    P("DERIVED TABLES AND FITS")
    P("=" * 100)

    # ------------------------------------------------------------------ Step 0: zeta, gamma
    zeta = cfg.zeta or 8
    if agg3:
        zf = zeta_from(agg3)
        zeta = cfg.zeta or zf["overall"]
        T["S0"] = dict(zeta=zeta, zeta_per_variant=zf["per"])
        kz = [r for r in agg3 if r["family"] == "Step0" and r["matrix"] == "coherent"]
        if kz:
            P("    Step 0's kappa_hat / kappa on the coherent matrix, [min, max] over sketches: " + ", ".join(
                f"zeta={r['zeta']}: [{r['kappa_ratio_min']:.3g}, {r['kappa_ratio_max']:.3g}]"
                for r in sorted(kz, key=lambda r: r["zeta"])))
        P("\n[Step 0 / zeta]  minimum safe zeta per solver variant (no failure at it or above, coherent + incoherent A)")
        for vn, z in zf["per"].items():
            cells = {r["zeta"]: r for r in agg3 if r["variant"] == vn and r["matrix"] == "coherent"}
            P(f"    {vn:<20} min safe zeta = {z if z is not None else 'none (fails even at the largest zeta)'}"
              f"    coherent-A failures by zeta: "
              + ", ".join(f"{zz}: {c['n_fail']}/{c['seeds']}" for zz, c in sorted(cells.items())))
        for nm in ("coherent", "incoherent"):
            t4 = {r["variant"]: r["time_ms"] for r in agg3 if r["matrix"] == nm and r["zeta"] == 4}
            t8 = {r["variant"]: r["time_ms"] for r in agg3 if r["matrix"] == nm and r["zeta"] == 8}
            if t4 and t8:
                P(f"    cost of zeta = 8 vs 4 on the {nm} matrix: "
                  + ", ".join(f"{v} {t8[v] / t4[v]:.2f}x" for v in t8 if v in t4 and t4[v] is not None
                              and np.isfinite(t4[v])))
    if dist3:
        P("    sketch distortion on range(A), median over sketches (Gaussian theory sqrt(n/d)):")
        for nm in ("coherent", "incoherent"):
            for z in sorted({r["zeta"] for r in dist3}):
                rr = sorted((r for r in dist3 if r["matrix"] == nm and r["zeta"] == z), key=lambda r: r["gamma"])
                P(f"      {nm:<11} zeta={z}: " + "  ".join(
                    f"g={r['gamma']:g}: {r['distortion_median']:.2f} ({r['gaussian_theory']:.2f})" for r in rr))
    if diag3:
        P("\n[Step 0 / diagnostics]  accuracy of kappa_hat = cond(R) and r_hat/||B||  (ratio = estimate / truth)")
        dT = {}
        for g, rr in by(diag3, "gamma").items():
            ok = [r for r in rr if r["kappa_true"] * U < 1e-3]
            klo, khi = min(r["kappa_ratio_min"] for r in ok), max(r["kappa_ratio_max"] for r in ok)
            rlo, rhi = min(r["r_ratio_min"] for r in ok), max(r["r_ratio_max"] for r in ok)
            eta = np.sqrt(1 / g)
            P(f"    d = {g:g}n: kappa_hat/kappa in [{klo:.2f}, {khi:.2f}]"
              f"   (Fact 1 allows [{(1 - eta) / (1 + eta):.2f}, {(1 + eta) / (1 - eta):.2f}]);"
              f"   r_hat/r* in [{rlo:.2f}, {rhi:.2f}]   (Gaussian theory {np.sqrt(1 + 1 / (g - 1)):.2f})")
            dT[f"{g:g}"] = dict(kappa_ratio=[klo, khi], r_ratio=[rlo, rhi])
        P(f"    ({len(diag3)} cells: kappa in 1e1..1e12, ||r*||/||b|| in 1e-8..0.5, dense and sparse, 5 sketches each)")
        T.setdefault("S0", {})["diagnostics"] = dT

    # ------------------------------------------------------------------ N1
    if R["1"]:
        cells = []
        for case, rs in by(R["1"], "case").items():
            fb = fam_best(rs)
            tq = fb.get("QR", (np.inf, None))[0]
            rnd = {f: v for f, v in fb.items() if f in RANDOMIZED}
            fr = min(rnd, key=lambda z: rnd[z][0]) if rnd else None
            tr = rnd[fr][0] if fr else np.inf
            ff, tf, vf = winner(rs, "fstable")
            cells.append(dict(ratio=rs[0]["ratio"], n=rs[0]["n"], m=rs[0]["m"], t_qr_ms=tq, t_rand_ms=tr,
                              rand_family=fr, rand_variant=rnd[fr][1] if fr else None,
                              winner=("QR" if tq <= tr else fr), speedup_vs_qr=tq / tr,
                              fwd_winner=ff, fwd_variant=vf))
        save_csv(out, "exp1_winner_grid", cells)
        ratios, ns = sorted({c["ratio"] for c in cells}), sorted({c["n"] for c in cells})
        P("\n[N1]  fastest backward-stable solver per (m/n, n) cell   [time(QR) / time(best randomized)]")
        P("    " + f"{'n \\ m/n':>9}" + "".join(f"{r:>20}" for r in ratios))
        for n in ns:
            txt = f"    {n:>9}"
            for r in ratios:
                c = [x for x in cells if x["n"] == n and x["ratio"] == r]
                txt += f"{'%s [%.2f]' % (c[0]['winner'], c[0]['speedup_vs_qr']) if c else '-':>20}"
            P(txt)
        best = None
        for a in ratios + [np.inf]:
            for b in ns + [np.inf]:
                mis, reg = 0, 0.0
                for c in cells:
                    yes = c["ratio"] >= a and c["n"] >= b
                    tb = min(c["t_qr_ms"], c["t_rand_ms"])
                    ch = c["t_rand_ms"] if yes else c["t_qr_ms"]
                    mis += ch > tb
                    reg += min(ch / tb - 1, 10.0)
                if best is None or (mis, reg) < best[:2]:
                    best = (mis, reg, a, b)
        mis, reg, a, b = best
        pa = max([r for r in ratios if r < a], default=None)
        pb = max([x for x in ns if x < b], default=None)
        P(f"    best rule 'randomized iff m/n >= a and n >= b':  a = {_fmt(a)}, b = {_fmt(b)}"
          f"   ({mis}/{len(cells)} cells misrouted, mean regret {100 * reg / len(cells):.1f}%)")
        P(f"    brackets: the m/n crossover lies in ({_fmt(pa)}, {_fmt(a)}], the n crossover in ({_fmt(pb)}, {_fmt(b)}]")
        T["N1"] = dict(m_over_n=a, n=b, bracket_m_over_n=[pa, a], bracket_n=[pb, b], misrouted=mis,
                       cells=len(cells))
    N1 = T.get("N1", dict(m_over_n=np.inf, n=np.inf))

    # ------------------------------------------------------------------ N2
    if R["2"]:
        sas = [r for r in R["2"] if r["family"] == "SAS" and r.get("tol") is not None]
        for r in sas:
            r["ratio_to_exact"] = r["time_ms"] / r["t_exact_ms"]
        save_csv(out, "exp2_sas_vs_exact", [
            {k: r.get(k) for k in ("case", "role", "m", "n", "tol", "d_sas", "m_over_d", "time_ms", "t_exact_ms",
                                   "exact_winner", "ratio_to_exact", "RS", "FE", "BE", "rs_ok", "sas_wins")}
            for r in sas])
        P("\n[N2]  SAS (d = ceil((1 + 1/tol) n)) vs the fastest backward-stable exact solver")
        cross = {}
        for (m, n), rr in by(sas, "m", "n").items():
            rr = sorted(rr, key=lambda r: -r["tol"])
            P(f"    {m} x {n}: exact = {rr[0]['exact_winner']} {rr[0]['t_exact_ms']:.0f} ms;  time(SAS)/time(exact) by tol: "
              + ", ".join(f"{r['tol']:g}: {r['ratio_to_exact']:.2f}{'' if r['rs_ok'] else '(RS>tol)'}" for r in rr))
            # crossing in d/m (time ratio rises with d): interpolate where SAS/exact = 1
            xs = [r["d_sas"] / r["m"] for r in rr]
            c = _crossing(xs, [1 / r["ratio_to_exact"] for r in rr])
            cross[(m, n)] = c
            if c:
                P(f"      interpolated break-even: d = m / {1 / c:.2f}   <=>   tol = {1 / (c * m / n - 1):.4f}")
        tols, mds = sorted({r["tol"] for r in sas}), sorted({r["m_over_d"] for r in sas})
        best = None
        for t in tols + [np.inf]:
            for c in mds + [np.inf]:
                mis, reg = 0, 0.0
                for r in sas:
                    yes = r["tol"] >= t and r["m_over_d"] >= c
                    ts = r["time_ms"] if r["rs_ok"] else np.inf
                    tb = min(ts, r["t_exact_ms"])
                    ch = ts if yes else r["t_exact_ms"]
                    mis += ch > tb
                    reg += min(ch / tb - 1, 10.0)
                if best is None or (mis, reg) < best[:2]:
                    best = (mis, reg, t, c)
        mis, reg, t, c = best
        yes = [r for r in sas if r["tol"] >= t and r["m_over_d"] >= c]
        if yes:                      # tightest values supported by a measured SAS win
            t, c = min(r["tol"] for r in yes), min(r["m_over_d"] for r in yes)
        main = [r for r in sas if r.get("role") == "main"]
        tm = min((r["tol"] for r in main if r["sas_wins"]), default=np.inf)
        cm = min((r["m_over_d"] for r in main if r["sas_wins"]), default=np.inf)
        ci = [1 / v for v in cross.values() if v]
        P(f"    main matrix alone: SAS is faster and meets RS <= tol for tol >= {_fmt(tm)}"
          f" (largest winning sketch: d = m / {_fmt(cm)})")
        P(f"    best joint rule over all shapes 'SAS iff tol >= t and (1 + 1/tol) n <= m / c':  t = {_fmt(t)}, c = {_fmt(c)}"
          f"   ({mis}/{len(sas)} cells misrouted)")
        if ci:
            P(f"    interpolated break-even c over shapes: " + ", ".join(f"{x:.2f}" for x in ci)
              + f"   (max = {max(ci):.2f}: the conservative choice)")
        T["N2"] = dict(tol=t, ratio=c, main_tol=tm, main_ratio=cm, breakeven_ratio=ci, misrouted=mis, cells=len(sas),
                       zeta=(T.get("S0", {}).get("zeta_per_variant", {}) or {}).get("SAS(g=4)"))

    # ------------------------------------------------------------------ N3
    N3 = np.inf
    if R["4"]:
        P("\n[N3]  where do the full-rank solvers break down, and where does CQRRPT-LS's rank detection take over?")
        P("      B = backward-stable pass; x = fails only because ||x|| > 1e3 ||x_ref||; - = BE > 1e-13 or non-finite")
        tab, cases4 = [], by(R["4"], "case")
        P(f"    {'case':<32}{'kappa_hat*u':>12}" + "".join(f"{f:>14}" for f in FAMILIES if f != "SAS")
          + f"{'CQRRPT rank':>13}{'|x| SPIR/CQRRPT':>17}")
        for case, rs in cases4.items():
            row = dict(case=case, matrix=rs[0].get("matrix"), kappa=rs[0]["kappa"], rho_rel=rs[0]["rho_rel"],
                       n=rs[0]["n"], kappa_true=rs[0]["kappa_true"], kappa_hat=rs[0]["kappa_hat"],
                       kappa_hat_u=rs[0]["kappa_hat"] * U, true_rank=rs[0]["true_rank"],
                       oracle_rank=rs[0]["oracle_rank"])
            txt = f"    {case:<32}{row['kappa_hat_u']:12.1e}"
            for f in FAMILIES:
                if f == "SAS":
                    continue
                fr = [r for r in rs if r["family"] == f]
                okb = [r for r in fr if r["bstable"]]
                bb = min(fr, key=lambda r: (not r["bstable"], r["xratio"], r["BE"]))
                row[f"{f}_pass"] = bool(okb)
                row[f"{f}_BE"] = bb["BE"]
                row[f"{f}_xratio"] = bb["xratio"]
                row[f"{f}_RS"] = bb["RS"]
                row[f"{f}_rho_over_u"] = bb["rho_over_u"]
                row[f"{f}_iters"] = bb["iters"]
                row[f"{f}_time_ms"] = min((r["time_ms"] for r in okb), default=np.nan)
                mk = "B" if okb else ("x" if bb["finite"] and bb["BE"] <= BE_PASS else "-")
                txt += f"{mk + ' %.0e' % bb['BE']:>14}"
            cq = [r for r in rs if r["family"] == "CQRRPT-LS"][0]
            row["cqrrpt_rank"] = cq["rank"]
            row["truncated"] = cq["rank"] is not None and cq["rank"] < rs[0]["n"]
            tab.append(row)
            P(txt + f"{str(cq['rank']) + '/' + str(rs[0]['n']):>13}{row['SPIR_xratio'] / row['CQRRPT-LS_xratio']:>17.1e}")
        save_csv(out, "exp4_rank_boundary", tab)
        res = {}
        for rho, sub in by(tab, "rho_rel").items():
            for f in ("QR", "IS-Momentum", "SPIR", "CQRRPT-LS"):
                c, _, br = _separate([r["kappa_hat_u"] for r in sub if r[f"{f}_pass"]],
                                     [r["kappa_hat_u"] for r in sub if not r[f"{f}_pass"]])
                res[f"{f} rho={rho:g}"] = dict(last_pass=br[0], first_fail=br[1])
            P(f"    ||r*||/||b|| = {rho:g}: first failure at kappa_hat*u = "
              + ", ".join(f"{f} {_fmt(res[f'{f} rho={rho:g}']['first_fail'], 2)}"
                          for f in ("QR", "IS-Momentum", "SPIR", "CQRRPT-LS")))
        trunc = [r["kappa_hat_u"] for r in tab if r["truncated"]]
        b_ = min(trunc) if trunc else np.inf
        fine = [r["kappa_hat_u"] for r in tab if r["SPIR_pass"] and r["QR_pass"] and r["kappa_hat_u"] < b_]
        a_ = max(fine) if fine else None
        N3 = _gm(a_, b_) if (a_ and np.isfinite(b_)) else b_
        below = [r for r in tab if r["kappa_hat_u"] < N3]
        above = [r for r in tab if r["kappa_hat_u"] >= N3]
        ill = [r for r in below if not (r["SPIR_pass"] and r["QR_pass"])]
        need = [r for r in above if not (r["SPIR_pass"] and r["QR_pass"]) and r["CQRRPT-LS_pass"]]
        P(f"    largest kappa_hat*u where SPIR and QR pass and CQRRPT-LS keeps full rank: {_fmt(a_)}")
        P(f"    smallest kappa_hat*u where CQRRPT-LS's pivoted sketch reports rank < n:   {_fmt(b_)}")
        P(f"    => N3 cutoff: kappa_hat*u >= {_fmt(N3)}   (geometric mean of that bracket)")
        P(f"    below the cutoff ({len(below)} cases): SPIR and QR both pass in {len(below) - len(ill)};"
          f" CQRRPT-LS passes in {sum(r['CQRRPT-LS_pass'] for r in below)}")
        for r in ill:
            P(f"        fails below the cutoff: {r['case']:<32} kappa_hat^2*r*u = "
              f"{r['kappa_hat'] ** 2 * r['rho_rel'] * U:.1e};  ||x||/||x_ref||: SPIR {r['SPIR_xratio']:.0e},"
              f" QR {r['QR_xratio']:.0e}, CQRRPT-LS {r['CQRRPT-LS_xratio']:.0e}"
              f" ({'pass' if r['CQRRPT-LS_pass'] else 'fail'}, rank {r['cqrrpt_rank']})")
        P(f"    above the cutoff ({len(above)} cases): CQRRPT-LS passes in {sum(r['CQRRPT-LS_pass'] for r in above)},"
          f" SPIR in {sum(r['SPIR_pass'] for r in above)}, QR in {sum(r['QR_pass'] for r in above)},"
          f" IS-Momentum in {sum(r['IS-Momentum_pass'] for r in above)};"
          f" CQRRPT-LS is the only passing solver in {sum(not (r['SPIR_pass'] or r['QR_pass'] or r['IS-Momentum_pass']) for r in need)}")
        for r in above:
            if not r["CQRRPT-LS_pass"]:
                P(f"        CQRRPT-LS fails above the cutoff: {r['case']:<32} rank {r['cqrrpt_rank']}/{r['n']},"
                  f" ||x||/||x_ref|| = {r['CQRRPT-LS_xratio']:.0e} (SPIR {r['SPIR_xratio']:.0e}, QR {r['QR_xratio']:.0e})")
        T["N3"] = dict(kappa_hat_u=N3, bracket=[a_, b_], per_solver=res, below=len(below), below_fail=len(ill),
                       above=len(above), above_cqrrpt_pass=sum(r["CQRRPT-LS_pass"] for r in above),
                       above_spir_pass=sum(r["SPIR_pass"] for r in above))

    # ------------------------------------------------------------------ N4
    N4 = dict(density=np.inf, dk=np.inf)
    if R["5"]:
        cells = []
        for case, rs in by(R["5"], "case").items():
            fb = fam_best(rs)
            di = {f: v for f, v in fb.items() if f in ("CQRRPT-LS", "QR")}
            it = {f: v for f, v in fb.items() if f in ("SPIR", "IS-Momentum")}
            fd = min(di, key=lambda z: di[z][0]) if di else None
            fi = min(it, key=lambda z: it[z][0]) if it else None
            td, ti = (di[fd][0] if fd else np.inf), (it[fi][0] if fi else np.inf)
            ff, tf, vf = winner(rs, "fstable")
            c = dict(density=rs[0]["density_nominal"], density_actual=rs[0]["density"], k=rs[0]["k"],
                     dk=rs[0]["density_nominal"] * rs[0]["k"], t_direct_ms=td, direct=fd, t_iter_ms=ti,
                     iterative=fi, iter_variant=it[fi][1] if fi else None,
                     winner=(fd if td <= ti else fi), winner_variant=(di[fd][1] if td <= ti else it[fi][1]),
                     direct_over_iter=td / ti, fwd_winner=ff, fwd_variant=vf)
            for f in FAMILIES:
                c[f"t_{f}_ms"] = fb.get(f, (np.nan,))[0]
            for g in (3, 6, 12):
                sr = [r for r in rs if r["variant"] == f"SPIR(g={g})" and r["bstable"]]
                c[f"t_SPIR_g{g}_ms"] = sr[0]["time_ms"] if sr else np.nan
            cells.append(c)
        save_csv(out, "exp5_winner_grid", cells)
        dens, ks = sorted({c["density"] for c in cells}), sorted({c["k"] for c in cells})
        P("\n[N4]  fastest backward-stable solver per (density, k) cell   [time(best direct) / time(best iterative)]")
        P("    " + f"{'density \\ k':>12}" + "".join(f"{k:>22}" for k in ks))
        for dn in dens:
            txt = f"    {dn:>12.3%}"
            for k in ks:
                c = [x for x in cells if x["density"] == dn and x["k"] == k][0]
                txt += f"{'%s [%.2f]' % (c['winner_variant'], c['direct_over_iter']):>22}"
            P(txt)
        best = None
        dks = sorted({c["dk"] for c in cells})
        for a in dens + [np.inf]:
            for b in dks + [np.inf]:
                mis, reg = 0, 0.0
                for c in cells:
                    yes = c["density"] >= a or c["dk"] >= b
                    tb = min(c["t_direct_ms"], c["t_iter_ms"])
                    ch = c["t_direct_ms"] if yes else c["t_iter_ms"]
                    mis += ch > tb
                    reg += min(ch / tb - 1, 10.0)
                if best is None or (mis, reg) < best[:2]:
                    best = (mis, reg, a, b)
        mis, reg, a, b = best
        P(f"    best rule 'direct iff density >= a or density*k >= b' on the grid:  a = {_fmt(a)}, b = {_fmt(b)}"
          f"   ({mis}/{len(cells)} cells misrouted, mean regret {100 * reg / len(cells):.1f}%)")
        # interpolated crossovers
        xd = {}
        for k in ks:
            rr = sorted((c for c in cells if c["k"] == k), key=lambda c: c["density"])
            xd[k] = _crossing([c["density"] for c in rr], [c["direct_over_iter"] for c in rr])
        xk = {}
        for dn in dens:
            rr = sorted((c for c in cells if c["density"] == dn), key=lambda c: c["k"])
            kc = _crossing([c["k"] for c in rr], [c["direct_over_iter"] for c in rr])
            xk[dn] = kc
        P("    interpolated break-even density by k: " + ", ".join(
            f"k={k}: {_fmt(v) if v is None else '%.3f%%' % (100 * v)}" for k, v in xd.items()))
        P("    interpolated break-even k by density: " + ", ".join(
            f"{dn:.3%}: {'none' if v is None else 'k=%.1f (density*k=%.3f)' % (v, dn * v)}" for dn, v in xk.items()))
        dkc = [dn * v for dn, v in xk.items() if v] + [k * v for k, v in xd.items() if v and k > 1]
        T["N4"] = N4 = dict(density=a, dk=b, misrouted=mis, cells=len(cells),
                            breakeven_density_k1=xd.get(1), breakeven_dk=sorted(dkc),
                            breakeven_density_by_k={str(k): v for k, v in xd.items()})
        # SPIR gamma
        P("    SPIR sketch size (geometric-mean time relative to the fastest SPIR variant in each cell):")
        gam = {}
        for nm, sel in (("sparse cells where an iterative solver wins", lambda c: c["winner"] in ("SPIR", "IS-Momentum")),
                        ("all sparse cells", lambda c: c["density"] < 1), ("dense cells", lambda c: c["density"] >= 1)):
            cc = [c for c in cells if sel(c) and all(np.isfinite(c[f"t_SPIR_g{g}_ms"]) for g in (3, 6, 12))]
            if not cc:
                continue
            gm = {g: float(np.exp(np.mean([np.log(c[f"t_SPIR_g{g}_ms"] / min(c[f"t_SPIR_g{x}_ms"] for x in (3, 6, 12)))
                                           for c in cc]))) for g in (3, 6, 12)}
            gam[nm] = gm
            P(f"      {nm:<46} " + ", ".join(f"gamma={g}: {v:.2f}x" for g, v in gm.items())
              + f"   -> gamma = {min(gm, key=gm.get)}   ({len(cc)} cells)")
        if gam:
            first = next(iter(gam.values()))
            T["L5_gamma"] = int(min(first, key=first.get))
            T["gamma_table"] = {k: {str(g): v for g, v in d.items()} for k, d in gam.items()}

    # ------------------------------------------------------------------ N5
    N5 = dict(P=np.inf)
    if R["6"]:
        cells6 = by(R["6"], "case")
        tab = []
        for case, rs in cells6.items():
            r0 = rs[0]
            row = dict(case=case, kind=r0["kind"], kappa=r0["kappa"], rho_rel=r0["rho_rel"], k=r0["k"],
                       kappa_hat=r0["kappa_hat"], rhat_rel=r0["rhat_rel"], P=r0["kappa_hat"] * r0["rhat_rel"],
                       kappa_hat_u=r0["kappa_hat"] * U, kappa_true=r0["kappa_true"], rstar_rel=r0["rstar_rel"])
            for r in rs:
                if r["family"] == "IS-Momentum":
                    g = f"g{r['gamma']:g}"
                    row.update({f"IS_{g}_BE": r["BE"], f"IS_{g}_bstable": r["bstable"], f"IS_{g}_fstable": r["fstable"],
                                f"IS_{g}_ms": r["time_ms"], f"IS_{g}_rho_over_u": r["rho_over_u"]})
            for flag in ("bstable", "fstable"):
                fb = fam_best(rs, flag)
                for f in FAMILIES:
                    row[f"t_{f}_{flag[0]}"] = fb.get(f, (np.nan,))[0]
                w = winner(rs, flag)
                row[f"winner_{flag[0]}"], row[f"winner_variant_{flag[0]}"] = w[0], w[2]
            tab.append(row)
        save_csv(out, "exp6_boundary", tab)
        P("\n[N5]  IS-Momentum backward error (worst over sketches) on the kappa x ||r*||/||b|| grid;"
          "  '!' = fails BE <= 1e-13, 'F!' = also fails forward stability")
        for kind in ("sparse", "dense"):
            for g in ("g20", "g4"):
                for k in sorted({r["k"] for r in tab}):
                    sub = [r for r in tab if r["kind"] == kind and r["k"] == k]
                    if not sub:
                        continue
                    rhos = sorted({r["rho_rel"] for r in sub})
                    P(f"    {kind}, IS-Mom(gamma={g[1:]}), k={k}:  rows kappa, columns ||r*||/||b|| = "
                      + ", ".join(f"{x:.0e}" for x in rhos))
                    for kap in sorted({r["kappa"] for r in sub}):
                        txt = f"      kappa={kap:.0e} "
                        for rho in rhos:
                            r = [x for x in sub if x["kappa"] == kap and x["rho_rel"] == rho][0]
                            mk = "" if r[f"IS_{g}_bstable"] else ("F!" if not r[f"IS_{g}_fstable"] else "!")
                            txt += f"{'%.0e%s' % (r[f'IS_{g}_BE'], mk):>12}"
                        P(txt)
        P("    Which Step-0 statistic separates 'IS-Momentum backward stable' from 'not'?"
          "  (rule: not stable iff statistic >= cutoff; the cutoff rejects every observed failure)")
        stats = {"P = kappa_hat * r_hat/||B||": "P", "kappa_hat * u": "kappa_hat_u", "r_hat/||B||": "rhat_rel"}
        sep = {}
        for g in ("g20", "g4"):
            for label, key in stats.items():
                c, mis, br = _separate([r[key] for r in tab if r[f"IS_{g}_bstable"]],
                                       [r[key] for r in tab if not r[f"IS_{g}_bstable"]])
                sep[(g, key)] = (c, mis, br)
                P(f"      IS-Mom(gamma={g[1:]:<2}) {label:<28} safe cutoff {_fmt(c):>12}   stable cells rejected needlessly:"
                  f" {mis}/{len(tab)}   (bracket {_fmt(br[0])} .. {_fmt(br[1])})")
        nfail = {g: sum(not r[f"IS_{g}_bstable"] for r in tab) for g in ("g20", "g4")}
        nffail = {g: sum(not r[f"IS_{g}_fstable"] for r in tab) for g in ("g20", "g4")}
        P(f"    IS-Momentum backward-stability failures: gamma=20: {nfail['g20']}/{len(tab)}, gamma=4: {nfail['g4']}/{len(tab)};"
          f"  forward-stability failures: gamma=20: {nffail['g20']}/{len(tab)}, gamma=4: {nffail['g4']}/{len(tab)}")
        # (c) does IS-Momentum ever beat SPIR / CQRRPT-LS when forward stability is enough?
        P("    (c) forward stability only: time(fastest forward-stable IS-Momentum) / time(fastest of SPIR, CQRRPT-LS, QR)")
        P("        competitors counted if forward stable [strict] / if forward or backward stable [relaxed]")
        ever = {}
        for kind in ("sparse", "dense"):
            for k in sorted({r["k"] for r in tab}):
                sub = [r for r in tab if r["kind"] == kind and r["k"] == k]
                res_ = {}
                for mode in ("strict", "relaxed"):
                    rat = []
                    for r in sub:
                        ts = [r[f"t_{f}_f"] for f in ("SPIR", "CQRRPT-LS", "QR")]
                        if mode == "relaxed":
                            ts += [r[f"t_{f}_b"] for f in ("SPIR", "CQRRPT-LS", "QR")]
                        ts = [x for x in ts if x is not None and np.isfinite(x)]
                        ti = r["t_IS-Momentum_f"]
                        rat.append(ti / min(ts) if ti is not None and np.isfinite(ti) and ts else np.inf)
                    fin = [x for x in rat if np.isfinite(x)]
                    res_[mode] = dict(wins=sum(x < 1 for x in rat), cells=len(sub), best_ratio=min(rat),
                                      median_ratio=float(np.median(fin)) if fin else None)
                ever[f"{kind} k={k}"] = res_
                P(f"      {kind:<6} k={k:<3} IS-Momentum fastest in {res_['strict']['wins']}/{len(sub)} [strict],"
                  f" {res_['relaxed']['wins']}/{len(sub)} [relaxed];  best ratio {res_['relaxed']['best_ratio']:.2f},"
                  f" median {res_['relaxed']['median_ratio'] if res_['relaxed']['median_ratio'] is not None else float('nan'):.2f}")
        g_use = "g20"
        fit = [r["IS_g20_BE"] / (r["P"] * U) for r in tab
               if r["kind"] == "dense" and np.isfinite(r["IS_g20_BE"]) and r["IS_g20_BE"] > 1e-15 and r["P"] > 0]
        cfit = float(np.exp(np.mean(np.log(fit)))) if fit else None
        if cfit:
            P(f"    scaling law on the dense family (cells with BE > 1e-15): BE(IS-Mom, gamma=20) ~ {cfit:.2g} * u * P"
              f"  (spread x{np.exp(np.std(np.log(fit))):.1f})  =>  BE = 1e-13 at P ~ {BE_PASS / (cfit * U):.2g}")
        N5 = dict(statistic="P", cutoff=sep[(g_use, "P")][0], misclassified=sep[(g_use, "P")][1],
                  P_cutoff=sep[(g_use, "P")][0], P_misclassified=sep[(g_use, "P")][1],
                  P_bracket=list(sep[(g_use, "P")][2]), P_scaling_constant=cfit, n_cells=len(tab),
                  other_statistics={k: dict(cutoff=sep[(g_use, k)][0], needless=sep[(g_use, k)][1])
                                    for k in stats.values()},
                  is_bfail=nfail, is_ffail=nffail, is_ever_faster=ever)
        T["N5"] = N5

    # ------------------------------------------------------------------ N6 (Exp. 7)
    allrows = [r for e in "123456" for r in R[e] if r.get("status") == "ok" and r.get("finite")]
    if allrows:
        P("\n[N6 / Exp. 7]  certificate rho/u over every run of Experiments 1-6")
        for r in allrows:
            r["rho_col_u"] = r["rho_col"] / U
        acc = [r for r in allrows if r["family"] != "SAS"]
        fl_be = [r for r in acc if not r["bstable"] and r["BE"] > BE_PASS]
        hid = [r for r in acc if not r["bstable"] and r["BE"] <= BE_PASS and r["xratio"] > BLOWUP]
        cert = {}
        for key, label in (("rho_col_u", "rho = max over right-hand sides (identical to the flowchart's formula for k = 1)"),
                           ("rho_over_u", "block rho with Frobenius norms over all k right-hand sides")):
            ps = [r[key] for r in acc if r["bstable"]]
            sas = [r[key] for r in allrows if r["family"] == "SAS" and r["xratio"] <= BLOWUP]
            c, mis, br = _separate(ps, [r[key] for r in fl_be])
            P(f"    {label}:")
            P(f"      backward-stable passes ({len(ps)} runs): max rho/u = {max(ps):.3g}"
              f"   (99th percentile {np.percentile(ps, 99):.3g}, median {np.median(ps):.3g})")
            for f in ("QR", "SPIR", "CQRRPT-LS", "IS-Momentum"):
                pf = [r[key] for r in acc if r["bstable"] and r["family"] == f]
                if pf:
                    P(f"        {f:<12} {len(pf):>5} passing runs, max rho/u = {max(pf):.3g}")
            if fl_be:
                P(f"      backward-error failures of QR / IS-Momentum / SPIR / CQRRPT-LS ({len(fl_be)} runs):"
                  f" min rho/u = {min(r[key] for r in fl_be):.3g}")
            if sas:
                P(f"      SAS runs ({len(sas)}): min rho/u = {min(sas):.3g}")
            P(f"      cutoff that rejects every failure: rho <= {_fmt(c)} * u   ({mis} of the {len(ps)} passing runs"
              f" would be re-solved needlessly; bracket {_fmt(br[0])} .. {_fmt(br[1])})")
            tag = "" if key == "rho_col_u" else "_block"
            cert.update({"cutoff" + tag: c, "max_pass" + tag: max(ps), "needless" + tag: mis,
                         "min_fail" + tag: min((r[key] for r in fl_be), default=None), "bracket" + tag: list(br)})
            if key == "rho_col_u":
                for r in sorted(fl_be, key=lambda r: r[key])[:5]:
                    P(f"        lowest failing:  exp {r['exp']} {r['case']} {r['variant']}: rho/u = {r[key]:.3g}, BE = {r['BE']:.1e}")
                for r in sorted((r for r in acc if r["bstable"]), key=lambda r: -r[key])[:5]:
                    P(f"        highest passing: exp {r['exp']} {r['case']} {r['variant']}: rho/u = {r[key]:.3g}, BE = {r['BE']:.1e}")
        cert.update(n_pass=sum(bool(r["bstable"]) for r in acc), n_fail=len(fl_be))
        P(f"    blow-ups the certificate cannot see (BE <= 1e-13 but ||x|| > 1e3 ||x_ref||): {len(hid)} runs,"
          f" {sum(r['rho_col_u'] <= cert['cutoff'] for r in hid)} of them below the cutoff")
        for r in sorted(hid, key=lambda r: r["rho_col_u"])[:6]:
            P(f"        exp {r['exp']} {r['case']:<34} {r['variant']:<18} rho/u = {r['rho_col_u']:.3g},"
              f" ||x||/||x_ref|| = {r['xratio']:.1e}, kappa_hat*u = {(r.get('kappa_hat') or r['kappa_true']) * U:.1e}")
        hid_lo = [r for r in hid if (r.get("kappa_hat") or r["kappa_true"]) * U < N3]
        P(f"      of these, {len(hid) - len(hid_lo)} have kappa_hat*u >= the N3 cutoff (caught by N3 before N6);"
          f" {len(hid_lo)} are below it (ill-posed: kappa^2 * r * u large, see [N3])")
        cert.update(hidden_blowups=len(hid), hidden_blowups_below_cutoff=sum(r["rho_col_u"] <= cert["cutoff"] for r in hid),
                    hidden_blowups_caught_by_N3=len(hid) - len(hid_lo))
        save_csv(out, "exp7_certificate", [
            {k: r.get(k) for k in ("exp", "case", "variant", "family", "zeta", "seed", "k", "kappa_hat", "BE",
                                   "rho_col_u", "rho_over_u", "xratio", "bstable", "fstable")} for r in allrows])
        # fallback: on every full-rank problem where a randomized solver failed the certificate,
        # does the candidate (with the same sketch settings as the failing run) pass?
        solvable = {(str(r["exp"]), r["case"]) for r in acc if r["bstable"]}
        bad = [r for r in acc if r["family"] in RANDOMIZED and not r["bstable"]
               and (r.get("kappa_hat") or r["kappa_true"]) * U < N3 and r["rho_col_u"] > cert["cutoff"]
               and (str(r["exp"]), r["case"]) in solvable]
        fb_tab = {}
        for cand in ("QR", "CQRRPT-LS"):
            ok = tot = 0
            seen = set()
            for r in bad:
                key = (str(r["exp"]), r["case"], r.get("seed"))
                if (cand, key) in seen:
                    continue
                seen.add((cand, key))
                rr = [x for x in R[str(r["exp"])[0]] if x["case"] == r["case"] and x["family"] == cand
                      and x.get("seed") == r.get("seed")]
                if not rr and cand == "QR" and str(r["exp"]).startswith("3"):
                    tot, ok = tot + 1, ok + 1          # Exp. 3 measures QR once per matrix: it passes
                    continue
                if rr:
                    tot += 1
                    ok += all(bool(x["bstable"]) for x in rr)
            fb_tab[cand] = (ok, tot)
        P(f"    fallback candidates: {len(bad)} randomized runs on numerically full-rank problems fail the certificate."
          "  On those problems (same sketch seed / zeta):")
        for cand, (ok, tot) in fb_tab.items():
            P(f"      {cand:<10} is backward stable in {ok}/{tot}")
        cert["fallback_table"] = {k: list(v) for k, v in fb_tab.items()}
        cert["fallback"] = "QR" if fb_tab["QR"][0] == fb_tab["QR"][1] else (
            "CQRRPT-LS" if fb_tab["CQRRPT-LS"][0] == fb_tab["CQRRPT-LS"][1] else "QR")
        T["N6"] = cert

    # ------------------------------------------------------------------ leaves
    def n1_yes(r):
        return r["m"] / r["n"] >= N1["m_over_n"] and r["n"] >= N1["n"]

    def n4_yes(r):
        return r["density"] >= min(N4["density"], 1.0) or r["density"] * r["k"] >= N4["dk"]

    def hard(r):
        return r["kappa_hat"] * r["rhat_rel"] >= N5.get("P_cutoff", np.inf)

    leaves = collections.OrderedDict((L, []) for L in ("L1", "L3", "L4", "L5", "L6"))
    for e in ("1", "4", "5", "6"):
        for case, rs in by(R[e], "case").items():
            r = rs[0]
            if e == "1" and not n1_yes(r):
                leaves["L1"].append(rs)
            elif r["kappa_hat"] * U >= N3:
                leaves["L3"].append(rs)
            elif n4_yes(r):
                leaves["L4"].append(rs)
            elif hard(r):
                leaves["L5"].append(rs)
            else:
                leaves["L6"].append(rs)
    hyp = dict(L1="Householder QR", L2="SAS", L3="CQRRPT-LS", L4="flops: SPIR / IS-Momentum; BLAS-3: CQRRPT-LS",
               L5="SPIR", L6="theory: IS-Momentum (vs SPIR)")
    LT = collections.OrderedDict()
    for L, cs in leaves.items():
        if cs:
            LT[L] = leaf_stats(cs, hyp[L])
    # backward-stability mode sends the easy sparse cells to Leaf 5 as well
    if leaves["L5"] or leaves["L6"]:
        LT["L5+L6 (backward mode)"] = leaf_stats(leaves["L5"] + leaves["L6"], "SPIR")
    T["leaves"] = LT

    # ================================================================== fill in the blanks
    P("\n" + "=" * 100)
    P("FILL-IN-THE-BLANKS SUMMARY" + (f"   [{hw['cpu']}, {hw['n_threads']} thread(s)]" if hw else ""))
    P("=" * 100)
    if "N1" in T:
        if np.isfinite(T["N1"]["m_over_n"]) and np.isfinite(T["N1"]["n"]):
            P(f"N1   Tall & wide enough?      m/n >= {_fmt(T['N1']['m_over_n'])}   AND   n >= {_fmt(T['N1']['n'])}")
        else:
            P("N1   Tall & wide enough?      never on this grid: Householder QR was the fastest backward-stable solver in every cell")
    if "N2" in T:
        P(f"N2   Rough residual OK?       tol >= {_fmt(T['N2']['tol'])}   AND   (1 + 1/tol) n <= m / {_fmt(T['N2']['ratio'])}")
        P(f"L2   SAS                      d = ceil((1 + 1/tol) n),   zeta = {_fmt(T['N2'].get('zeta'))}")
    if "S0" in T:
        P(f"S0   Shared sketch            zeta = {T['S0'].get('zeta')}   (d = {T.get('L5_gamma', STEP0_GAMMA):g} n)")
    if "N3" in T:
        P(f"N3   Rank-deficient?          kappa_hat * u >= {_fmt(T['N3']['kappa_hat_u'])}")
        P(f"L3   CQRRPT-LS                zeta = {_fmt((T.get('S0', {}).get('zeta_per_variant', {}) or {}).get('CQRRPT-LS(g=1.25)'))}"
          f" (minimum safe for CQRRPT-LS itself)")
    if "N4" in T:
        P(f"N4   Dense / many RHS?        density >= {_fmt(T['N4']['density'])}   OR   density * k >= {_fmt(T['N4']['dk'])}")
    if "N5" in T:
        P(f"N5   Hard / inconsistent?     kappa_hat * r_hat/||B|| >= {_fmt(T['N5']['P_cutoff'])}"
          f"   (rejects every IS-Momentum backward-stability failure; {T['N5']['P_misclassified']}/{T['N5']['n_cells']}"
          f" stable cells rejected needlessly)")
    if "L5_gamma" in T:
        P(f"L5   SPIR                     d = {T['L5_gamma']} n,   zeta = "
          f"{_fmt((T.get('S0', {}).get('zeta_per_variant', {}) or {}).get('SPIR(g=3)'))} (minimum safe for SPIR itself)")
    if "N6" in T:
        P(f"N6   Certificate              rho <= {_fmt(T['N6']['cutoff'])} * u"
          f"   (max over all backward-stable passes {T['N6']['max_pass']:.3g} u, min over failures {_fmt(T['N6']['min_fail'])} u)")
        P(f"FB   Fallback                 {T['N6']['fallback']}")

    P("\nLEAF TABLE   (winner = the solver that is the fastest passing one in the most cases routed to the leaf)")
    P(f"  {'leaf':<24}{'cases':>6}  {'hypothesis':<46}{'fastest backward-stable':<36}{'fastest forward-stable':<36}")
    rows_lt = []
    if "N2" in T and R["2"]:
        sas = [r for r in R["2"] if r["family"] == "SAS" and r.get("tol") is not None
               and r["tol"] >= T["N2"]["tol"] and r["m_over_d"] >= T["N2"]["ratio"]]
        if sas:
            w = sum(r["sas_wins"] for r in sas)
            sp_ = float(np.exp(np.mean([np.log(r["t_exact_ms"] / r["time_ms"]) for r in sas])))
            P(f"  {'L2':<24}{len(sas):>6}  {'SAS':<46}{'(SAS is not backward stable)':<36}"
              f"under 'RS <= tol': SAS ({w}/{len(sas)} wins, {sp_:.1f}x faster than exact)")
            T["L2"] = dict(n_cases=len(sas), hypothesis="SAS", sas_wins=w, speedup_vs_exact=sp_)
            rows_lt.append(dict(leaf="L2", cases=len(sas), hypothesis="SAS", backward_winner="",
                                forward_winner="", note=f"SAS wins {w}/{len(sas)} under RS <= tol; {sp_:.1f}x vs exact"))
    for L, st in LT.items():
        def cell(d):
            if not d["winner"]:
                return "none"
            w = d["winner"]
            return (f"{w} ({d['wins'].get(w, 0)}/{st['n_cases']} wins" + ("" if d["reliable"] else
                    f", passes {d['passes'].get(w, 0)}") + ")")
        P(f"  {L:<24}{st['n_cases']:>6}  {st['hypothesis']:<46}{cell(st['bstable']):<36}{cell(st['fstable']):<36}")
        rows_lt.append(dict(leaf=L, cases=st["n_cases"], hypothesis=st["hypothesis"],
                            backward_winner=st["bstable"]["winner"], backward_wins=json.dumps(st["bstable"]["wins"]),
                            backward_passes=json.dumps(st["bstable"]["passes"]),
                            backward_geo_slowdown=json.dumps(st["bstable"]["geo_slowdown"]),
                            forward_winner=st["fstable"]["winner"], forward_wins=json.dumps(st["fstable"]["wins"]),
                            forward_passes=json.dumps(st["fstable"]["passes"]),
                            forward_geo_slowdown=json.dumps(st["fstable"]["geo_slowdown"])))
    P("  per leaf and family: cases passed / cases, and geometric-mean time relative to the fastest passing solver")
    for L, st in LT.items():
        for flag_, nm in (("bstable", "backward"), ("fstable", "forward ")):
            d = st[flag_]
            P(f"    {L:<22} {nm}: " + ",  ".join(
                f"{f} {d['passes'].get(f, 0)}/{st['n_cases']}" + (f" {d['geo_slowdown'][f]:.2f}x" if f in d['geo_slowdown'] else "")
                for f in FAMILIES if f != "SAS"))
    # how strict is 'FE <= 10 FE(QR)' for solvers that are backward stable?
    ddrows = [r for e in "1456" for r in R[e] if r["bstable"] and r["ref_kind"] == "dd" and r["QR_FE"]]
    if ddrows:
        P("  forward error of backward-stable runs relative to QR's (well-posed cases, exact reference):")
        fer = {}
        for f in ("IS-Momentum", "SPIR", "CQRRPT-LS"):
            v = [r["FE"] / max(r["QR_FE"], U) for r in ddrows if r["family"] == f]
            if v:
                fer[f] = dict(median=float(np.median(v)), max=float(max(v)), frac_over_10=float(np.mean(np.array(v) > 10)))
                P(f"    {f:<12} FE / FE(QR): median {np.median(v):.1f}, max {max(v):.0f};"
                  f"  fails 'FE <= 10 FE(QR)' in {100 * np.mean(np.array(v) > 10):.0f}% of {len(v)} backward-stable runs")
        T["fe_vs_qr"] = fer
    save_csv(out, "leaf_table", rows_lt)

    P("\nFLAGS   (empirical winner vs the naive flop prediction; prunable branches)")
    fl = []

    def flag(s):
        fl.append(s)
        P("  * " + s)
    if "L1" in LT and LT["L1"]["bstable"]["winner"] not in (None, "QR"):
        flag(f"Leaf 1: hypothesis QR, measured {LT['L1']['bstable']['winner']}.")
    if "L3" in LT and LT["L3"]["bstable"]["winner"] != "CQRRPT-LS":
        flag(f"Leaf 3: hypothesis CQRRPT-LS, measured {LT['L3']['bstable']['winner']}.")
    if "L4" in LT:
        w = LT["L4"]["bstable"]["winner"]
        flag(f"Leaf 4: the flop count predicts SPIR / IS-Momentum (O(mn log 1/u) vs 3mn^2); measured winner {w}"
             + (" -> the BLAS-3 hypothesis holds, the flop prediction is contradicted." if w == "CQRRPT-LS" else "."))
    if "L5" in LT and LT["L5"]["bstable"]["winner"] != "SPIR":
        flag(f"Leaf 5: hypothesis SPIR, measured {LT['L5']['bstable']['winner']}.")
    if "L6" in LT:
        wf, wb = LT["L6"]["fstable"]["winner"], LT["L6"]["bstable"]["winner"]
        if wf != "IS-Momentum":
            flag(f"Leaf 6: theory favours IS-Momentum (no inner products); measured forward-stable winner {wf},"
                 f" backward-stable winner {wb} -> N5 / Leaf 6 can be pruned (route everything to Leaf 5).")
    elif "N5" in T and not leaves["L6"]:
        flag("Leaf 6 received no test case under the fitted N5 cutoff.")
    if "N5" in T:
        ev = T["N5"]["is_ever_faster"]
        tot = sum(v["relaxed"]["wins"] for v in ev.values())
        tots = sum(v["strict"]["wins"] for v in ev.values())
        ncell = sum(v["relaxed"]["cells"] for v in ev.values())
        flag(f"IS-Momentum is faster than every backward-stable solver in {tot}/{ncell} cells of Exp. 6"
             f" ({tots}/{ncell} if the competitors must also pass 'FE <= 10 FE(QR)')"
             + (" -> it never beats SPIR / CQRRPT-LS." if tot == 0 else "."))
    if "N6" in T and T["N6"].get("hidden_blowups"):
        flag(f"{T['N6']['hidden_blowups']} runs pass BE <= 1e-13 with ||x|| blown up > 1e3x "
             f"({T['N6']['hidden_blowups_below_cutoff']} of them also pass the N6 certificate): rho cannot see rank"
             f" deficiency. N3 catches {T['N6']['hidden_blowups_caught_by_N3']} of them, so N3 must run before N6.")
    T["flags"] = fl

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else ("inf" if np.isinf(o) else float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "thresholds.json"), "w") as f:
        json.dump(clean(T), f, indent=1)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"\nraw tables, thresholds.json and summary.txt: {out}")
    return T


# =========================================================================================
EXPERIMENTS = collections.OrderedDict([("3", exp3), ("1", exp1), ("2", exp2), ("4", exp4), ("5", exp5), ("6", exp6)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", default="all", help="'all' or an integer (e.g. 1)")
    ap.add_argument("--exp", default="all", help="comma-separated experiment numbers, e.g. 3,5 (7 = summary)")
    ap.add_argument("--quick", action="store_true", help="small problems (smoke test)")
    ap.add_argument("--reps", type=int, default=3, help="timed repetitions per solver (median reported)")
    ap.add_argument("--zeta", type=int, default=0, help="override the zeta used in Exps. 1, 2, 4-6 (default: from Exp. 3)")
    ap.add_argument("--out", default=None, help="output folder (default results/flowchart_discovery)")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the summary from the saved CSVs")
    cfg = ap.parse_args(argv)
    if cfg.threads != "all":
        int(cfg.threads)
    cfg.out = cfg.out or (DEFAULT_OUT + ("_quick" if cfg.quick else ""))
    hw = banner(cfg.threads)
    hw["quick"] = cfg.quick
    want = list(EXPERIMENTS) if cfg.exp == "all" else [e.strip() for e in cfg.exp.split(",")]
    t00 = time.perf_counter()
    if not cfg.summary_only:
        os.makedirs(cfg.out, exist_ok=True)
        for e, f in EXPERIMENTS.items():
            if e in want:
                t0 = time.perf_counter()
                f(cfg)
                log(f"  [Exp. {e} took {time.perf_counter() - t0:.0f} s]")
        with open(os.path.join(cfg.out, "hardware.json"), "w") as f:
            json.dump(hw, f, indent=1)
    else:
        try:
            with open(os.path.join(cfg.out, "hardware.json")) as f:
                hw = json.load(f)
        except OSError:
            pass
    summarize(cfg, hw)
    log(f"total {time.perf_counter() - t00:.0f} s")


if __name__ == "__main__":
    main()
