"""
Is the fixed MLP baseline a fair comparison in Condition C?

why: with alpha = 1e-4 and ~1,150 weights fitted to 100 points, the paper's MLP can fit
noise. a clear symptom is TRAINING MSE far BELOW the noise variance sigma^2
(an honest fit to the true law would give training MSE ~ sigma^2). condition C's
PySR-vs-MLP gap may mostly measure that overfit.

this script compares, on the same datasets as the main experiment:
  paper_cfg   the fixed MLP exactly as in src/ml_baseline.py
  cv_alpha    same architecture, alpha chosen by 5-fold CV inside each training set
              (no access to the noiseless law or to the test grids)
and reports train MSE / sigma^2, interpolation MSE, extrapolation MSE.

how:
    python mlp_regularization_check.py                    # 10 replicates (slow: ~hours on 1 CPU)
    python mlp_regularization_check.py --replicates 3     # quick look
    python mlp_regularization_check.py --conditions C --replicates 10

output: results/mlp_regularization_check.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold

from src.datasets import generate_dataset
from src.metrics import evaluate_regressor
from src.ml_baseline import build_mlp

CONFIG_PATH = "config/main_config.json"
OUTPUT_PATH = "results/mlp_regularization_check.csv"
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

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


def main(replicates, name_filters, cv_folds, cv_max_iter):
    os.makedirs("results", exist_ok=True)
    rows = []
    for c in load_conditions():
        if name_filters and not any(c["name"].startswith(f) or f in c["name"] for f in name_filters):
            continue
        N, x_max, sigma = c["N"], c["x_max"], c["sigma"]
        for rep in range(replicates):
            X, Y = generate_dataset(N, x_max, sigma, 1000 + rep, 2000 + rep)
            seed = 4000 + rep

            # 1) the paper's fixed configuration
            paper = build_mlp(seed).fit(X, Y)

            # 2) alpha chosen by CV on the noisy training data only
            base = clone(build_mlp(seed)).set_params(
                regressor__mlp__max_iter=cv_max_iter, regressor__mlp__max_fun=2 * cv_max_iter)
            search = GridSearchCV(
                base, {"regressor__mlp__alpha": ALPHAS},
                cv=KFold(cv_folds, shuffle=True, random_state=seed),
                scoring="neg_mean_squared_error", refit=True, n_jobs=1)
            search.fit(X, Y)

            for label, model, alpha in [("paper_cfg", paper, 1e-4),
                                        ("cv_alpha", search, search.best_params_["regressor__mlp__alpha"])]:
                m = evaluate_regressor(model, X_train=X, Y_train=Y, x_max=x_max, n_points=2000)
                rows.append({"condition": c["name"], "replicate": rep, "variant": label,
                             "alpha": alpha, "sigma2": sigma ** 2,
                             "train_mse_over_sigma2": m["training_mse"] / sigma ** 2, **m})
            print(f"{c['name']} rep={rep} chosen alpha={search.best_params_['regressor__mlp__alpha']}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False)
    print("\nMedians by condition and variant")
    print(df.groupby(["condition", "variant"])[
        ["train_mse_over_sigma2", "interpolation_mse", "extrapolation_mse"]].median().to_string())
    print("\n(train_mse_over_sigma2 << 1  =>  the network is fitting noise)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-max-iter", type=int, default=10000)
    a = ap.parse_args()
    main(a.replicates, a.conditions, a.cv_folds, a.cv_max_iter)