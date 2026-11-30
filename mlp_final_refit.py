"""
final fit of the CV-tuned MLP.

why: mlp_regularization_check.py chose alpha by 5-fold CV using 10,000-iteration fits,
and then refit the winner with that same 10,000-iteration limit. many ConvergenceWarnings
appeared, and the output cannot say whether the FINAL models converged.

this script reuses the alpha chosen for each dataset (from the existing CSV, so
no CV is repeated), refits with the paper's full settings, records whether each fit
converged, and writes a file with the same column layout as before so that
evaluate_best_rule.py can read it with --mlp-file.

usage:
    python mlp_final_refit.py
    python evaluate_best_rule.py --mlp-file results/mlp_cv_refit_final.csv
"""

import json
import os
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.datasets import generate_dataset
from src.metrics import evaluate_regressor
from src.ml_baseline import build_mlp

CONFIG_PATH = "config/main_config.json"
INPUT_PATH = "results/mlp_regularization_check.csv"
OUTPUT_PATH = "results/mlp_cv_refit_final.csv"


def main():
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cond = {c["name"]: c for c in cfg["conditions"]}

    prev = pd.read_csv(INPUT_PATH)
    chosen = prev[prev["variant"] == "cv_alpha"][["condition", "replicate", "alpha"]]

    rows = []
    for _, r in chosen.iterrows():
        c = cond[r["condition"]]
        rep = int(r["replicate"])
        X, Y = generate_dataset(c["N"], c["x_max"], c["sigma"], 1000 + rep, 2000 + rep)

        model = build_mlp(4000 + rep)
        model.set_params(regressor__mlp__alpha=float(r["alpha"]))  # all other settings = paper's
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X, Y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        m = evaluate_regressor(model, X_train=X, Y_train=Y, x_max=c["x_max"], n_points=2000)
        rows.append({"condition": r["condition"], "replicate": rep, "variant": "cv_alpha",
                     "alpha": float(r["alpha"]), "sigma2": c["sigma"] ** 2,
                     "train_mse_over_sigma2": m["training_mse"] / c["sigma"] ** 2,
                     "converged": converged, **m})
        print(f"{r['condition']} rep={rep} alpha={r['alpha']} converged={converged}")

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nConverged: {int(out['converged'].sum())} of {len(out)}")
    print(out.groupby("condition")[["train_mse_over_sigma2", "interpolation_mse",
                                    "extrapolation_mse"]].median().to_string())
    if not out["converged"].all():
        print("\nSome fits did not converge: report that count, or raise max_iter for those.")


if __name__ == "__main__":
    main()