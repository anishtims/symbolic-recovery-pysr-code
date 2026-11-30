"""
final rerun of the MLP baseline for the main experiment. all 30 MLP fits are regenerated under the final fixed protocol:
    max_iter = 50000
    tol      = 1e-6

The same datasets and model seeds as main_experiment.py are used.

output:
    results/mlp_results_v2.csv
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.datasets import generate_dataset
from src.information import expected_kl_divergence
from src.metrics import evaluate_regressor
from src.ml_baseline import fit_mlp


CONFIG_PATH = "config/main_config.json"
OUTPUT_PATH = "results/mlp_results_v2.csv"


def load_config():
    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def get_mlp_estimator(model):
    return model.regressor_.named_steps["mlp"]


def run_mlp_rerun():

    os.makedirs(
        "results",
        exist_ok=True,
    )

    config = load_config()

    replicates = int(
        config["replicates"]
    )

    n_points = int(
        config["interpolation_points"]
    )

    conditions = config["conditions"]

    rows = []

    total_runs = (
        len(conditions)
        * replicates
    )

    print()
    print("=" * 90)
    print("FINAL MLP BASELINE RERUN")
    print("=" * 90)
    print(
        f"Conditions      : {len(conditions)}"
    )
    print(
        f"Replicates      : {replicates}"
    )
    print(
        f"Total MLP fits  : {total_runs}"
    )
    print(
        f"Output          : {OUTPUT_PATH}"
    )
    print("=" * 90)

    for condition in conditions:

        name = condition["name"]
        N = condition["N"]
        x_max = condition["x_max"]
        sigma = condition["sigma"]

        theoretical_dkl = (
            expected_kl_divergence(
                x_max=x_max,
                sigma=sigma,
                N=N,
            )
        )

        print()
        print("-" * 90)
        print(
            f"{name} | "
            f"N={N} | "
            f"X_max={x_max} | "
            f"sigma={sigma} | "
            f"D_KL={theoretical_dkl:.6f}"
        )
        print("-" * 90)

        for replicate in range(
            replicates
        ):

            # the same seeds as main_experiment.py
            seed_x = 1000 + replicate
            seed_noise = 2000 + replicate
            seed_mlp = 4000 + replicate

            X, Y = generate_dataset(
                N=N,
                x_max=x_max,
                sigma=sigma,
                seed_x=seed_x,
                seed_noise=seed_noise,
            )

            print()
            print(
                f">>> {name} | "
                f"replicate={replicate} | "
                f"MLP | seed={seed_mlp}"
            )

            start = time.time()

            warning_messages = []
            error_message = ""

            try:
                with warnings.catch_warnings(
                    record=True
                ) as caught_warnings:

                    warnings.simplefilter(
                        "always"
                    )

                    model = fit_mlp(
                        X,
                        Y,
                        seed=seed_mlp,
                    )

                convergence_warnings = [
                    w for w in caught_warnings
                    if issubclass(
                        w.category,
                        ConvergenceWarning,
                    )
                ]

                warning_messages = [
                    str(w.message)
                    for w in convergence_warnings
                ]

                elapsed = (
                    time.time() - start
                )

                diagnostics = (
                    evaluate_regressor(
                        model,
                        X_train=X,
                        Y_train=Y,
                        x_max=x_max,
                        n_points=n_points,
                    )
                )

                mlp_estimator = (
                    get_mlp_estimator(
                        model
                    )
                )

                n_iter = int(
                    mlp_estimator.n_iter_
                )

                max_iter = int(
                    mlp_estimator.get_params(
                        deep=False
                    )["max_iter"]
                )

                loss = getattr(
                    mlp_estimator,
                    "loss_",
                    np.nan,
                )

                converged = (
                    len(convergence_warnings) == 0
                )

                status = (
                    "CONVERGED"
                    if converged
                    else "WARNING"
                )

                result = {
                    "condition": name,
                    "replicate": replicate,
                    "model": "MLP",
                    "N": N,
                    "x_max": x_max,
                    "sigma": sigma,
                    "theoretical_dkl": theoretical_dkl,
                    "dataset_seed_x": seed_x,
                    "dataset_seed_noise": seed_noise,
                    "model_seed": seed_mlp,
                    "runtime_seconds": elapsed,
                    "runtime_minutes": elapsed / 60.0,
                    "expression": "",
                    "training_mse": diagnostics[
                        "training_mse"
                    ],
                    "interpolation_mse": diagnostics[
                        "interpolation_mse"
                    ],
                    "interpolation_max_abs_error": diagnostics[
                        "interpolation_max_abs_error"
                    ],
                    "extrapolation_mse": diagnostics[
                        "extrapolation_mse"
                    ],
                    "extrapolation_max_abs_error": diagnostics[
                        "extrapolation_max_abs_error"
                    ],
                    "taxonomy_class": np.nan,
                    "taxonomy_name": "Not Applicable",
                    "functional_mse": np.nan,
                    "candidate_dkl": np.nan,
                    "candidate_decision_error": np.nan,
                    "n_iter": n_iter,
                    "max_iter": max_iter,
                    "converged": converged,
                    "loss": loss,
                    "warning": (
                        " | ".join(
                            warning_messages
                        )
                    ),
                    "error": "",
                }

                print(
                    f"    status={status} | "
                    f"n_iter={n_iter} | "
                    f"train={diagnostics['training_mse']:.6g} | "
                    f"interp={diagnostics['interpolation_mse']:.6g} | "
                    f"extra={diagnostics['extrapolation_mse']:.6g}"
                )

                if not converged:
                    print(
                        "    ConvergenceWarning detected."
                    )

            except Exception as exc:

                elapsed = (
                    time.time() - start
                )

                error_message = repr(
                    exc
                )

                print(
                    f"    status=ERROR | "
                    f"{error_message}"
                )

                result = {
                    "condition": name,
                    "replicate": replicate,
                    "model": "MLP",
                    "N": N,
                    "x_max": x_max,
                    "sigma": sigma,
                    "theoretical_dkl": theoretical_dkl,
                    "dataset_seed_x": seed_x,
                    "dataset_seed_noise": seed_noise,
                    "model_seed": seed_mlp,
                    "runtime_seconds": elapsed,
                    "runtime_minutes": elapsed / 60.0,
                    "expression": "",
                    "training_mse": np.nan,
                    "interpolation_mse": np.nan,
                    "interpolation_max_abs_error": np.nan,
                    "extrapolation_mse": np.nan,
                    "extrapolation_max_abs_error": np.nan,
                    "taxonomy_class": np.nan,
                    "taxonomy_name": "RUN_ERROR",
                    "functional_mse": np.nan,
                    "candidate_dkl": np.nan,
                    "candidate_decision_error": np.nan,
                    "n_iter": np.nan,
                    "max_iter": np.nan,
                    "converged": False,
                    "loss": np.nan,
                    "warning": "",
                    "error": error_message,
                }

            rows.append(
                result
            )

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    warning_count = int(
        (
            df["warning"].fillna("")
            != ""
        ).sum()
    )

    error_count = int(
        (
            df["error"].fillna("")
            != ""
        ).sum()
    )

    converged_count = int(
        df["converged"].sum()
    )

    print()
    print("=" * 90)
    print("FINAL MLP RERUN COMPLETE")
    print("=" * 90)
    print(
        f"Rows written : {len(df)}"
    )
    print(
        f"Converged    : {converged_count}/{len(df)}"
    )
    print(
        f"Warnings     : {warning_count}/{len(df)}"
    )
    print(
        f"Errors       : {error_count}/{len(df)}"
    )
    print(
        f"Output       : {OUTPUT_PATH}"
    )
    print("=" * 90)

    if len(df) != total_runs:
        raise RuntimeError(
            f"Expected {total_runs} rows, "
            f"but got {len(df)}."
        )

    if warning_count != 0:
        raise RuntimeError(
            "ConvergenceWarnings remain. "
            "Do NOT merge into final_results.csv yet."
        )

    if error_count != 0:
        raise RuntimeError(
            "Run errors remain. "
            "Do NOT merge into final_results.csv yet."
        )

    print()
    print(
        "SUCCESS: all MLP fits completed "
        "without convergence warnings."
    )


if __name__ == "__main__":
    run_mlp_rerun()