"""
real_data.py -- run the flowchart solver (meta.meta_lstsq) on real least-squares problems.

    python real_data.py list                     datasets, sources, download sizes
    python real_data.py fetch NAME [NAME ...]    download into data/ (once; cached)
    python real_data.py card NAME                the problem's characteristics, WITHOUT the route:
                                                 write your hypothesis from this
    python real_data.py run NAME [options]       route + every solver + pass/fail + timing
    python real_data.py run all [options]        every dataset that is already in data/

run options
    --k K              number of right-hand sides to keep (classification sets: one column per
                       class, one-hot; default: all of them)
    --tol T            accept a residual within (1 + T) of optimal (lets N2 pick sketch-and-solve)
    --stability S      backward (default) or forward
    --scale S          none (default: raw features + intercept column) or std (standardized)
    --thresholds J     thresholds.json of a sweep run; default: meta.THRESHOLDS (Run 1).
                       The Run-2 thresholds are run alongside automatically when they exist.
    --reps R           timed repetitions per solver (default 3)
    --threads T        BLAS / sketch threads (default all physical cores)

Every problem is min ||B - A X||_F with A = features (+ a column of ones), B = target(s).
Accuracy is measured exactly as in flowchart_discovery.py: Karlson-Walden backward error
<= 1e-13 and ||x|| <= 1e3 ||x_ref|| ("bstable"), with x_ref from double-double refinement when
A is numerically full rank and the truncated SVD solution otherwise.

Output: results/real_data/<name>.csv (one row per solver) and <name>.txt (the printed report).
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":                 # BLAS reads these when it is first loaded
    _a = sys.argv[1:]
    _T = next((_a[i + 1] for i, a in enumerate(_a) if a == "--threads" and i + 1 < len(_a)), "all")
    if _T != "all":
        for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[_v] = str(int(_T))

import argparse
import gzip
import io
import shutil
import tarfile
import time
import urllib.request
import zipfile

import numpy as np
import scipy.io
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results", "real_data")
RUN2 = os.path.join(HERE, "results", "flowchart_discovery_m4_rep2", "thresholds.json")

UCI = "https://archive.ics.uci.edu/static/public"
SS = "https://suitesparse-collection-website.herokuapp.com/MM"
MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist"

# name: (description, files to download, approx. download size, storage)
DATASETS = {
    "well1850": ("SuiteSparse HB/well1850: 1850 x 712 sparse least-squares test matrix (Harwell-Boeing LSQ set)",
                 [f"{SS}/HB/well1850.tar.gz"], "62 KB", "sparse"),
    "illc1850": ("SuiteSparse HB/illc1850: 1850 x 712 ill-conditioned least-squares test matrix (Harwell-Boeing LSQ set)",
                 [f"{SS}/HB/illc1850.tar.gz"], "60 KB", "sparse"),
    "superconduct": ("UCI Superconductivity: 21263 materials x 81 features, target = critical temperature",
                     [f"{UCI}/464/superconductivty+data.zip"], "~7 MB", "dense"),
    "onlinenews": ("UCI Online News Popularity: 39644 articles x 58 features, target = log(1 + shares)",
                   [f"{UCI}/332/online+news+popularity.zip"], "~7 MB", "dense"),
    "ctslices": ("UCI CT slice localization: 53500 images x 384 features, target = slice position",
                 [f"{UCI}/206/relative+location+of+ct+slices+on+axial+axis.zip"], "~35 MB", "dense"),
    "mnist": ("MNIST training set: 60000 images x 784 pixels (sparse), B = one-hot labels (k = 10)",
              [f"{MNIST}/train-images-idx3-ubyte.gz", f"{MNIST}/train-labels-idx1-ubyte.gz"], "10 MB", "sparse"),
    "covtype": ("UCI Covertype: 581012 plots x 54 features (44 binary; sparse), B = one-hot cover type (k = 7)",
                [f"{UCI}/31/covertype.zip"], "~11 MB", "sparse"),
    "landmark": ("SuiteSparse Pereyra/landmark: 71952 x 2704 sparse least-squares matrix",
                 [f"{SS}/Pereyra/landmark.tar.gz"], "14 MB", "sparse"),
    "yearmsd": ("UCI YearPredictionMSD: 515345 songs x 90 audio features, target = release year",
                [f"{UCI}/203/yearpredictionmsd.zip"], "~200 MB", "dense"),
    "susy": ("UCI SUSY: 5,000,000 collision events x 18 features, B = signal/background label",
             [f"{UCI}/279/susy.zip"], "~900 MB (large)", "dense"),
}


# =========================================================================================
# Download and parse
# =========================================================================================
def _path(url):
    return os.path.join(DATA, url.rsplit("/", 1)[1].replace("+", "_"))


def fetch(name):
    os.makedirs(DATA, exist_ok=True)
    for url in DATASETS[name][1]:
        dst = _path(url)
        if os.path.exists(dst):
            print(f"  {name}: {os.path.basename(dst)} already in data/")
            continue
        print(f"  {name}: downloading {url}")
        tmp = dst + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (course project)"})
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        os.replace(tmp, dst)
        print(f"    {os.path.getsize(dst) / 1e6:.1f} MB")


def have(name):
    return all(os.path.exists(_path(u)) for u in DATASETS[name][1])


def _zip_member(zpath, suffix):
    """Open the (largest) member of a zip whose name ends with `suffix`; unwraps nested zips."""
    z = zipfile.ZipFile(zpath)
    names = [i for i in z.infolist() if i.filename.lower().endswith(suffix) and "__macosx" not in i.filename.lower()]
    if names:
        return z.open(max(names, key=lambda i: i.file_size))
    inner = [i for i in z.infolist() if i.filename.lower().endswith(".zip")]
    for i in inner:
        try:
            return _zip_member(io.BytesIO(z.read(i)), suffix)
        except FileNotFoundError:
            pass
    raise FileNotFoundError(f"no *{suffix} in {zpath}: {[i.filename for i in z.infolist()]}")


def _csv(fh, skip_header=True, usecols=None):
    import csv
    text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
    rd = csv.reader(text)
    header = [h.strip() for h in next(rd)] if skip_header else None
    rows = []
    for row in rd:
        if row:
            rows.append(row if usecols is None else [row[j] for j in usecols])
    return header, rows


def _mtx(tpath, name):
    import warnings
    with tarfile.open(tpath) as t, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        A = scipy.io.mmread(t.extractfile(f"{name}/{name}.mtx"))
        bname = f"{name}/{name}_b.mtx"
        b = None
        if bname in t.getnames():
            b = scipy.io.mmread(t.extractfile(bname))
            b = np.asarray(b.toarray() if sp.issparse(b) else b, dtype=float)
    A = sp.csr_matrix(A, dtype=float)
    if A.shape[0] < A.shape[1]:
        A = A.T.tocsr()
    return A, b


def load(name):
    """(A without intercept, B (m x k), storage, notes)."""
    url = DATASETS[name][1]
    rng = np.random.default_rng(20251207)
    if name in ("well1850", "illc1850", "landmark"):
        A, b = _mtx(_path(url[0]), name)
        note = "b from the collection" if b is not None else "b = random N(0,1), seed 20251207 (no b in the collection)"
        if b is None:
            b = rng.standard_normal(A.shape[0])
        return A, np.reshape(b, (A.shape[0], -1)), note
    if name == "superconduct":
        h, rows = _csv(_zip_member(_path(url[0]), "train.csv"))
        X = np.array(rows, dtype=float)
        return X[:, :-1], X[:, -1:], "target = critical_temp"
    if name == "onlinenews":
        h, rows = _csv(_zip_member(_path(url[0]), "onlinenewspopularity.csv"))
        X = np.array([r[2:] for r in rows], dtype=float)     # drop url, timedelta
        return X[:, :-1], np.log1p(X[:, -1:]), "dropped url, timedelta; target = log(1 + shares)"
    if name == "ctslices":
        h, rows = _csv(_zip_member(_path(url[0]), ".csv"))
        X = np.array(rows, dtype=float)
        return X[:, 1:-1], X[:, -1:], "dropped patientId; target = reference (slice position)"
    if name == "yearmsd":
        h, rows = _csv(_zip_member(_path(url[0]), ".txt"), skip_header=False)
        X = np.array(rows, dtype=float)
        return X[:, 1:], X[:, :1], "target = year"
    if name == "susy":
        cache = os.path.join(DATA, "susy.npy")         # parsing 5M text rows takes minutes: do it once
        if os.path.exists(cache):
            X = np.load(cache)
        else:
            fh = _zip_member(_path(url[0]), ".csv.gz")
            X = np.loadtxt(gzip.open(fh), delimiter=",")
            np.save(cache, X)
        return X[:, 1:], X[:, :1], "target = label (0/1)"
    if name == "covtype":
        fh = _zip_member(_path(url[0]), ".data.gz")
        X = np.loadtxt(gzip.open(fh), delimiter=",")
        y = X[:, -1].astype(int)
        B = (y[:, None] == np.arange(1, 8)[None, :]).astype(float)
        return sp.csr_matrix(X[:, :-1]), B, "one-hot cover type (classes 1..7)"
    if name == "mnist":
        with gzip.open(_path(url[0])) as f:
            img = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
        with gzip.open(_path(url[1])) as f:
            lab = np.frombuffer(f.read(), np.uint8, offset=8)
        B = (lab[:, None] == np.arange(10)[None, :]).astype(float)
        return sp.csr_matrix(img.astype(float) / 255.0), B, "pixels / 255; one-hot digit (0..9)"
    raise KeyError(name)


def problem(name, k=None, scale="none"):
    """A (with intercept column), B, notes.  Dense data as Fortran-order ndarray."""
    A, B, note = load(name)
    storage = DATASETS[name][3]
    if name in ("well1850", "illc1850", "landmark"):
        intercept = False                            # a matrix from the collection: use as is
    else:
        intercept = True
    if scale == "std":
        Ad = A.toarray() if sp.issparse(A) else A
        mu, sd = Ad.mean(0), Ad.std(0)
        sd[sd == 0] = 1.0
        Ad = (Ad - mu) / sd
        A = sp.csr_matrix(Ad) if storage == "sparse" else Ad
        note += "; standardized columns"
    if intercept:
        one = np.ones((A.shape[0], 1))
        A = sp.hstack([A, sp.csr_matrix(one)], format="csr") if sp.issparse(A) else np.hstack([A, one])
        note += "; + intercept column"
    if storage == "dense":
        A = np.asfortranarray(A.toarray() if sp.issparse(A) else A, dtype=float)
    else:
        A = sp.csr_matrix(A, dtype=float)
    if k is not None:
        B = B[:, :k]
    return A, np.asfortranarray(B, dtype=float), note


# =========================================================================================
# Report
# =========================================================================================
def card(name, A, B, note):
    """Characteristics a hypothesis can be built from -- deliberately not the route."""
    m, n = A.shape
    k = B.shape[1]
    dens = A.nnz / (m * n) if sp.issparse(A) else float(np.count_nonzero(A)) / (m * n)
    cn = np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel()) if sp.issparse(A) else np.linalg.norm(A, axis=0)
    zero = int(np.sum(cn == 0))
    nz = cn[cn > 0]
    lines = [
        f"{name}: {DATASETS[name][0]}",
        f"  {note}",
        f"  m = {m},  n = {n},  m/n = {m / n:.1f},  k = {k} right-hand side(s)",
        f"  storage = {'scipy.sparse CSR' if sp.issparse(A) else 'dense ndarray'},  density (nnz / mn) = {dens:.4f}"
        + ("  (the flowchart sees density 1 for dense storage)" if not sp.issparse(A) else ""),
        f"  dense copy would take {8 * m * n / 1e9:.2f} GB",
        f"  column norms: min {nz.min():.3g}, max {nz.max():.3g} (ratio {nz.max() / nz.min():.3g}); all-zero columns: {zero}",
        f"  ||B|| per column: {', '.join(f'{v:.3g}' for v in np.linalg.norm(B, axis=0)[:10])}"
        + (" ..." if k > 10 else ""),
    ]
    return "\n".join(lines)


def run(name, cfg):
    import adaptive
    import flowchart_discovery as fd
    import meta

    fd.pin_threads(cfg.threads)
    A, B, note = problem(name, cfg.k, cfg.scale)
    m, n = A.shape
    k = B.shape[1]
    lines = []

    def P(s=""):
        print(s, flush=True)
        lines.append(s)

    P(card(name, A, B, note))
    t0 = time.perf_counter()
    orc = fd.Oracle(A)
    ref = fd.Ref(orc, B, orc.tsvd_solve(B))
    P(f"  [reference: kappa(A) = {orc.kappa:.3g}, numerical rank {orc.rank}/{n}, "
      f"||r*||/||B|| = {ref.rstar_rel:.3g}, x_ref by {'double-double refinement' if ref.kind == 'dd' else 'truncated SVD'}; "
      f"{time.perf_counter() - t0:.1f} s]")

    T1 = meta.load_thresholds(cfg.thresholds) if cfg.thresholds else {}
    configs = [("meta[Run1]" if not cfg.thresholds else "meta[" + os.path.basename(os.path.dirname(cfg.thresholds)) + "]", T1)]
    if not cfg.thresholds and os.path.exists(RUN2):
        configs.append(("meta[Run2]", meta.load_thresholds(RUN2)))
    T = dict(meta.THRESHOLDS, **T1)
    infos = {}

    def meta_fn(label, TO):
        def f(A_, b_, s_):
            x, info = meta.meta_lstsq(A_, b_, tol=cfg.tol, stability=cfg.stability, seed=s_, thresholds=TO)
            infos[label] = info
            return x, info
        return f

    def adaptive_fn(A_, b_, s_):
        x, info = adaptive.adaptive_lstsq(A_, b_, tol=cfg.tol, seed=s_)
        infos["adaptive"] = info
        return x, info

    vs = fd.variants(T["S0_zeta"], sas=())
    vs += [fd.VAR(lbl, "META", None, None, meta_fn(lbl, TO)) for lbl, TO in configs]
    vs.append(fd.VAR("adaptive_lstsq", "ADAPTIVE", None, None, adaptive_fn))
    if cfg.tol is not None:
        g = 1 + 1 / cfg.tol
        if g * n < m:
            vs.append(fd.VAR(f"SAS(g={g:g})", "SAS", g, T["L2_zeta"],
                             lambda A_, b_, s_, g=g: fd.rl.sas(A_, b_, gamma=g, zeta=T["L2_zeta"], seed=s_)))
    rows = fd.run_case("real", name, A, B, orc, ref, vs, reps=cfg.reps, seed0=1234)
    passed = (lambda r: r["RS"] <= cfg.tol) if cfg.tol is not None else (lambda r: bool(r["bstable"]))
    for r in rows:
        r["passed"] = bool(passed(r))

    status = {r["variant"]: r["status"] for r in rows}
    P()
    for lbl, _ in configs:
        if lbl not in infos:
            P(f"  {lbl} raised an error ({status.get(lbl)}): no route recorded")
            continue
        P(f"  route taken by {lbl}:")
        for s in infos[lbl]["path"]:
            P(f"      {s}")
    if "adaptive" in infos:
        P(f"  route taken by adaptive_lstsq: {' -> '.join(map(str, infos['adaptive'].get('path', [])))}")
    else:
        P(f"  adaptive_lstsq raised an error ({status.get('adaptive_lstsq')})")
    P()
    P(f"  {'solver':<22}{'time ms':>10}  {'BE':>9}  {'FE':>9}  {'rho/u':>9}  {'|x|/|x_ref|':>11}  pass")
    fixed = [r for r in rows if r["family"] not in ("META", "ADAPTIVE")]
    best = min((r for r in fixed if r["passed"] and np.isfinite(r["time_ms"])), key=lambda r: r["time_ms"], default=None)
    for r in sorted(rows, key=lambda r: (r["family"] in ("META", "ADAPTIVE"), r["time_ms"] if np.isfinite(r["time_ms"]) else 1e30)):
        P(f"  {r['variant']:<22}{r['time_ms']:>10.4g}  {r['BE']:>9.2g}  {r['FE']:>9.2g}  {r['rho_over_u']:>9.3g}  "
          f"{r['xratio']:>11.3g}  {'yes' if r['passed'] else 'NO'}"
          + ("" if r["status"] == "ok" else f"  ({r['status']})"))
    P()
    if best:
        P(f"  fastest passing fixed solver: {best['variant']} ({best['time_ms']:.4g} ms)")
        for r in rows:
            if r["family"] in ("META", "ADAPTIVE"):
                lab = r["variant"]
                inf = infos.get("adaptive" if lab == "adaptive_lstsq" else lab)
                if inf is None:
                    P(f"  {lab:<16} raised an error ({r['status']})  FAILS")
                    continue
                chosen = inf.get("solver") or inf.get("method")
                P(f"  {lab:<16} chose {chosen!s:<14} leaf {inf.get('leaf', '-')!s:<4} "
                  f"{'passes' if r['passed'] else 'FAILS '}  time / best = {r['time_ms'] / best['time_ms']:.2f}x")
    else:
        P("  no fixed solver passes on this problem")
    os.makedirs(OUT, exist_ok=True)
    tag = name + (f"_k{cfg.k}" if cfg.k else "") + (f"_tol{cfg.tol:g}" if cfg.tol else "") + \
        ("_std" if cfg.scale == "std" else "") + ("_fwd" if cfg.stability == "forward" else "")
    fd.save_csv(OUT, tag, rows)
    with open(os.path.join(OUT, tag + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    P(f"  saved results/real_data/{tag}.csv and .txt")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("list", "fetch", "card", "run"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--stability", default="backward", choices=("backward", "forward"))
    ap.add_argument("--scale", default="none", choices=("none", "std"))
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", default="all")
    cfg = ap.parse_args(argv)
    names = cfg.names
    if names == ["all"]:
        names = [d for d in DATASETS if have(d)] if cfg.cmd != "fetch" else [d for d in DATASETS if d != "susy"]
    for nm in names:
        if nm not in DATASETS:
            ap.error(f"unknown dataset {nm!r}; choose from {', '.join(DATASETS)}")
    if cfg.cmd == "list":
        for d, (desc, urls, size, _) in DATASETS.items():
            print(f"  {d:<13}{'[in data/]' if have(d) else '':<11}{size:<16}{desc}")
            for u in urls:
                print(f"  {'':<40}{u}")
        return
    for nm in names:
        if cfg.cmd == "fetch":
            fetch(nm)
            continue
        if not have(nm):
            print(f"  {nm}: not downloaded yet -> python real_data.py fetch {nm}")
            continue
        if cfg.cmd == "card":
            A, B, note = problem(nm, cfg.k, cfg.scale)
            print(card(nm, A, B, note))
        else:
            run(nm, cfg)
        print()


if __name__ == "__main__":
    main()
