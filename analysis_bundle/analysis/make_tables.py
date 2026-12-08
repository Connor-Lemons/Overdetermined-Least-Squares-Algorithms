"""make_tables.py -- LaTeX tables (booktabs) from results/*.json into tables/*.tex."""
import json, os, numpy as np

os.makedirs("tables", exist_ok=True)
U = 2.0 ** -53


def sci(v, d=1):
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    mant = v / 10 ** e
    return f"${mant:.{d}f}\\times10^{{{e}}}$"


def write(name, body):
    open(f"tables/{name}.tex", "w").write(body)


# T1: problem families
e1 = json.load(open("results/e1_accuracy.json"))
desc = {"cheb": "Chebyshev basis, uniform samples", "kernel-lownoise": "Gaussian kernel, low noise",
        "kernel-highnoise": "Gaussian kernel, high noise", "mono": "Monomial basis",
        "cheb-clustered": "Chebyshev basis, clustered samples"}
rows = []
for f, r in e1.items():
    k = r["diag"]["kappa"]; rho = (r["fe_scale"] / U - k) / k ** 2
    rows.append(f"{desc[f]} & {r['meta']['n']} & {sci(k)} & {sci(r['diag']['rel_resid'])} & "
                f"{r['diag']['coherence']:.0f} / {20000 // r['meta']['n']} & {sci(max(k * rho, 0))} \\\\")
write("t1_problems", "\\begin{tabular}{lrrrrr}\n\\toprule\nProblem & $n$ & $\\kappa(A)$ & $\\|r\\|/\\|b\\|$ & "
      "coherence (max) & $\\theta$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# T2: accuracy (medians)
meths = ["QR", "SAS", "Momentum", "SPIR", "CQRRPT"]
rows = []
for f, r in e1.items():
    fe = " & ".join(sci(np.median([x["fe_rel"] for x in r["methods"][m]])) for m in meths)
    be = " & ".join(sci(np.median([x["be"] for x in r["methods"][m]])) for m in meths)
    rows.append(f"\\multirow{{2}}{{*}}{{{desc[f]}}} & FE/scale & {fe} \\\\\n & BE & {be} \\\\")
write("t2_accuracy", "\\begin{tabular}{llrrrrr}\n\\toprule\nProblem & metric & " + " & ".join(meths) +
      " \\\\\n\\midrule\n" + "\n\\midrule\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# T3: speedup grid
e2 = json.load(open("results/e2_crossover.json"))
rows = []
for r in e2["runs"]:
    rows.append(f"{r['m']:,} & {r['n']} & {r['QR']['t']:.3f} & " + " & ".join(
        f"{r['QR']['t'] / r[k]['t']:.2f}" for k in ("SPIR", "Momentum", "CQRRPT", "SAS")) + " \\\\")
write("t3_speedup", "\\begin{tabular}{rrrrrrr}\n\\toprule\n$m$ & $n$ & QR [s] & SPIR & Momentum & CQRRPT & SAS \\\\\n"
      "\\midrule\n" + "\n".join(rows).replace(",", "{,}") + "\n\\bottomrule\n\\end{tabular}\n")

# T4: robustness (coherent) and rank deficiency
e4 = json.load(open("results/e4_robustness.json"))
rows = []
for z in (1, 2, 4, 8):
    cells = [next(x for x in e4["coherent"] if x["zeta"] == z and x["method"] == m) for m in ("SAS", "Momentum", "SPIR", "CQRRPT")]
    rows.append(f"{z} & " + " & ".join(f"{100 * c['success']:.0f}\\%" for c in cells) + " \\\\")
write("t4_coherent", "\\begin{tabular}{rrrrr}\n\\toprule\n$\\zeta$ & SAS & Momentum & SPIR & CQRRPT \\\\\n\\midrule\n" +
      "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
rows = [f"{x['method']} & {x['rs']:+.1e} & {sci(x['xnorm_ratio'])} \\\\" for x in e4["rankdef"]]
write("t5_rankdef", "\\begin{tabular}{lrr}\n\\toprule\nMethod & residual vs.\\ optimum & $\\|x\\|/\\|x_{\\min}\\|$ \\\\\n"
      "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# T6: recommender
if os.path.exists("results/e5_recommender.json"):
    e5 = json.load(open("results/e5_recommender.json"))
    rows = [f"{x['family']} & {x['m']:,}$\\times${x['n']} & {x['target']} & {x['oracle']} & {x['choice']} & "
            f"{'yes' if x['success'] else 'no'} & {x['ratio']:.2f} & {x['t_qr'] / x['t_oracle']:.2f} \\\\" for x in e5]
    write("t6_recommender", "\\begin{tabular}{lllllrrr}\n\\toprule\nProblem & size & target & oracle & choice & met? & "
          "time/oracle & QR/oracle \\\\\n\\midrule\n" + "\n".join(rows).replace(",", "{,}") +
          "\n\\bottomrule\n\\end{tabular}\n")
print("tables written:", sorted(os.listdir("tables")))
