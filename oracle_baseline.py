"""
Oracle baseline: what does a statistically sensible model selector achieve
on the SAME data PySR saw?

WHY
---
D_KL(f, best quadratic) says how different f is from ONE alternative. It does not
say whether the data can support choosing the true structure among realistic
candidates. This script asks that directly, without any symbolic search:

  candidates (all fitted by least squares):
    linear      a*x                  (1 parameter)
    quadratic   a1*x + a2*x^2        (2 parameters)
    rational1   x/(x+b)              (1 parameter)  <- the true family, b = 1
    rational2   A*x/(B*x+1)          (2 parameters) <- the paper's structural family

  selection: BIC and AIC (Gaussian likelihood, unknown sigma).

It also records the least-squares estimate b-hat of the one-parameter law, so
the "Exact Symbolic" 1% criterion can be compared with ordinary estimator noise.

HOW
---
Part 1: the exact 30 datasets of the main experiment (seeds 1000+i / 2000+i).
Part 2: many fresh datasets per condition (Monte Carlo) for stable percentages.

    python oracle_baseline.py                # 30 main datasets + 1000 MC per condition
    python oracle_baseline.py --mc 200       # quicker

Outputs: results/oracle_main_datasets.csv, results/oracle_montecarlo_summary.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.datasets import generate_dataset
from src.physical_law import f

CONFIG_PATH = "config/main_config.json"

DEFAULT_CONDITIONS = [
    {"name": "A", "N": 100, "x_max": 0.5, "sigma": 0.01},
    {"name": "B", "N": 100, "x_max": 1.0, "sigma": 0.02},
    {"name": "C", "N": 100, "x_max": 2.0, "sigma": 0.05},
]


def load_conditions():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            return json.load(fh)["conditions"]
    return DEFAULT_CONDITIONS


# ---------------------------------------------------------------- fitters
def fit_linear(x, y):
    a = (x @ y) / (x @ x)
    r = y - a * x
    return float(r @ r), 1, a


def fit_quadratic(x, y):
    Z = np.c_[x, x * x]
    c, *_ = np.linalg.lstsq(Z, y, rcond=None)
    r = y - Z @ c
    return float(r @ r), 2, c


def fit_rational1(x, y):
    res = least_squares(lambda p: y - x / (x + p[0]), [1.0], bounds=(1e-6, 100.0))
    return float(res.fun @ res.fun), 1, float(res.x[0])


def fit_rational2(x, y):
    lower = [-100.0, -0.99 / x.max()]
    res = least_squares(lambda p: y - p[0] * x / (p[1] * x + 1.0), [1.0, 1.0],
                        bounds=(lower, [100.0, 100.0]))
    return float(res.fun @ res.fun), 2, res.x


FITTERS = {"linear": fit_linear, "quadratic": fit_quadratic,
           "rational1": fit_rational1, "rational2": fit_rational2}


def analyse(x, y):
    n = len(y)
    fits = {name: fn(x, y) for name, fn in FITTERS.items()}
    bic = {m: n * np.log(v[0] / n) + v[1] * np.log(n) for m, v in fits.items()}
    aic = {m: n * np.log(v[0] / n) + 2 * v[1] for m, v in fits.items()}
    b_hat = fits["rational1"][2]
    return {
        "bic_pick": min(bic, key=bic.get),
        "aic_pick": min(aic, key=aic.get),
        "b_hat": b_hat,
        "exact_1pct": abs(1.0 / b_hat - 1.0) <= 0.01,   # same criterion as the taxonomy
        "rss_linear": fits["linear"][0],
        "rss_quadratic": fits["quadratic"][0],
        "rss_rational1": fits["rational1"][0],
    }


def is_rational(pick):
    return pick in ("rational1", "rational2")


# ---------------------------------------------------------------- main
def main(n_mc, replicates):
    os.makedirs("results", exist_ok=True)
    conditions = load_conditions()

    # Part 1: the same datasets the main experiment used
    rows = []
    for c in conditions:
        for rep in range(replicates):
            X, Y = generate_dataset(c["N"], c["x_max"], c["sigma"], 1000 + rep, 2000 + rep)
            out = analyse(X.ravel(), Y)
            rows.append({"condition": c["name"], "replicate": rep, **out})
    main_df = pd.DataFrame(rows)
    main_df.to_csv("results/oracle_main_datasets.csv", index=False)

    # Part 2: Monte Carlo with fresh seeds
    summary = []
    rng = np.random.default_rng(2026)
    for c in conditions:
        recs = []
        for _ in range(n_mc):
            sx, sn = rng.integers(10**6, 10**9, size=2)
            X, Y = generate_dataset(c["N"], c["x_max"], c["sigma"], int(sx), int(sn))
            recs.append(analyse(X.ravel(), Y))
        d = pd.DataFrame(recs)
        summary.append({
            "condition": c["name"], "n_datasets": n_mc,
            "P_rational_by_BIC": d["bic_pick"].map(is_rational).mean(),
            "P_rational_by_AIC": d["aic_pick"].map(is_rational).mean(),
            "b_hat_mean": d["b_hat"].mean(), "b_hat_sd": d["b_hat"].std(),
            "P_exact_within_1pct": d["exact_1pct"].mean(),
        })
    pd.DataFrame(summary).to_csv("results/oracle_montecarlo_summary.csv", index=False)

    print("\nPart 1: the 30 main-experiment datasets")
    print(main_df.groupby("condition").agg(
        rational_by_BIC=("bic_pick", lambda s: s.map(is_rational).mean()),
        b_hat_sd=("b_hat", "std"), exact_1pct=("exact_1pct", "mean")).to_string())
    print("\nPart 2: Monte Carlo")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=1000)
    ap.add_argument("--replicates", type=int, default=10)
    args = ap.parse_args()
    main(args.mc, args.replicates)