"""
Corrected PySR-vs-MLP comparison.

why: the paper's PySR errors in Conditions A and B came from the linear expressions that
model_selection="score" returned. the PySR candidates selected by PySR's default
rule ("best") are the rational law, so those comparisons must be redone. The MLP
is also compared in two variants (paper's fixed config, CV-tuned alpha).

what it does:
for every run it evaluates, against the noiseless law f(x):
    interpolation MSE on  [0, X_max]      (2000 points, as in the paper)
    extrapolation MSE on  [2 X_max, 5 X_max]
for the expression chosen by the "score" rule and by the "best" rule (from
results/hof_summary_500.csv), and joins the MLP rows from
results/mlp_regularization_check.csv (or the clean refit file if you pass it).
no new fitting is done.

usage
    python evaluate_best_rule.py
    python evaluate_best_rule.py --mlp-file results/mlp_cv_refit_final.csv

outputs: results/pysr_rules_vs_mlp.csv (one row per replicate) and a printed summary.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import sympy as sp
from scipy.stats import wilcoxon

from src.physical_law import f

X0 = sp.Symbol("x0")
CONFIG_PATH = "config/main_config.json"
DEFAULT_XMAX = {"A": 0.5, "B": 1.0, "C": 2.0}


def x_max_for(condition):
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            for c in json.load(fh)["conditions"]:
                if c["name"] == condition:
                    return float(c["x_max"])
    return DEFAULT_XMAX[condition.split()[1]]


def grid_mse(expr_str, grid):
    try:
        expr = sp.sympify(str(expr_str), locals={"x0": X0, "x": X0})
        fn = sp.lambdify(X0, expr, modules=["numpy"])
        with np.errstate(all="ignore"):
            y = np.broadcast_to(np.asarray(fn(grid), dtype=float), grid.shape)
        if not np.all(np.isfinite(y)):
            return np.inf
        return float(np.mean((y - f(grid)) ** 2))
    except Exception:
        return np.inf


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main(mlp_file, n_points):
    summ = pd.read_csv("results/hof_summary_500.csv")
    mlp = pd.read_csv(mlp_file)

    rows = []
    for _, r in summ.iterrows():
        xm = x_max_for(r["condition"])
        gi = np.linspace(0.0, xm, n_points)
        ge = np.linspace(2 * xm, 5 * xm, n_points)
        rec = {"condition": r["condition"], "replicate": int(r["replicate"])}
        for rule in ("score", "best"):
            rec[f"pysr_{rule}_interp"] = grid_mse(r[f"{rule}_expr"], gi)
            rec[f"pysr_{rule}_extrap"] = grid_mse(r[f"{rule}_expr"], ge)
        for variant in ("paper_cfg", "cv_alpha"):
            m = mlp[(mlp["condition"] == r["condition"]) & (mlp["replicate"] == r["replicate"])
                    & (mlp["variant"] == variant)]
            if len(m):
                rec[f"mlp_{variant}_interp"] = float(m["interpolation_mse"].iloc[0])
                rec[f"mlp_{variant}_extrap"] = float(m["extrapolation_mse"].iloc[0])
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv("results/pysr_rules_vs_mlp.csv", index=False)

    pd.set_option("display.width", 220)
    cols = [c for c in df.columns if c.endswith(("_interp", "_extrap"))]
    print("MEDIANS (MSE against the noiseless law)")
    print(df.groupby("condition")[cols].median().T.to_string())

    # Paired comparison: PySR 'best' vs MLP cv_alpha, exact Wilcoxon, Holm over all tests
    tests = []
    for cond, g in df.groupby("condition"):
        for metric in ("interp", "extrap"):
            a, b = g[f"pysr_best_{metric}"].to_numpy(), g[f"mlp_cv_alpha_{metric}"].to_numpy()
            try:
                p = float(wilcoxon(a, b, method="exact").pvalue)
            except Exception:
                p = float("nan")
            tests.append({"condition": cond, "metric": metric,
                          "median_ratio_pysr_over_mlp": float(np.median(a / b)),
                          "fraction_pysr_better": float(np.mean(a < b)), "p_exact": p})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t["p_exact"].fillna(1.0).to_numpy())
    print("\nPAIRED: PySR('best') vs MLP(cv_alpha); ratio < 1 means PySR has the lower error")
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp-file", default="results/mlp_regularization_check.csv")
    ap.add_argument("--n-points", type=int, default=2000)
    a = ap.parse_args()
    main(a.mlp_file, a.n_points)