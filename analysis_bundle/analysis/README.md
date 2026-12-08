# Analysis: how to reproduce

Run from this folder (it imports `../randls.py` and `../experiments.py`).
Timing experiments must run alone on the machine (no other heavy processes).

| Step | Script | Output | Time (2 cores) |
|---|---|---|---|
| E1 accuracy and stability | `python e1_accuracy.py` | results/e1_accuracy.json | ~2 min |
| E1b momentum backward error vs θ | `python e1b_theta.py` | results/e1b_theta.json | ~1 min |
| E2 crossover vs QR (timing) | `python e2_crossover.py` | results/e2_crossover.json | ~12 min |
| E3 γ / ζ tuning (timing) | `python e3_tuning.py` | results/e3_tuning.json | ~20 min |
| E4 robustness | `python e4_robustness.py` | results/e4_robustness.json | ~2 min |
| E5 recommender vs oracle (timing; needs E2 and E3) | `python e5_recommender.py` | results/e5_recommender.json | ~8 min |
| Figures | `python make_figures.py` | figures/*.pdf, *.png | seconds |
| Tables | `python make_tables.py` | tables/*.tex (booktabs; T2 needs \usepackage{multirow}) | seconds |

Modules: `problems.py` (regression test problems), `costmodel.py` (time model),
`recommender.py` (`solve(A, b, target)`). Findings: `RESULTS.md`.
