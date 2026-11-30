"""
main prediction-vs-law-recovery experiment.

scientific question:
can a predictive model achieve strong interpolation accuracy without recovering the underlying physical law?

models:
1. PySR symbolic regression
2. Small fixed MLP black-box predictor

conditions:
Three information regimes inherited from the validated pilot.

replicates 10 independent dataset realizations per condition.

Total:
30 datasets
x 2 models
= 60 model fits.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.datasets import generate_dataset
from src.equivalence import (
    candidate_decision_error,
    candidate_expected_dkl,
    classify_expression,
    functional_mse,
)
from src.information import expected_kl_divergence
from src.metrics import (
    evaluate_regressor,
    make_extrapolation_grid,
)
from src.ml_baseline import fit_mlp
from src.symbolic_recovery import run_pysr

CONFIG_PATH = (
    "config/main_config.json"
)

OUTPUT_PATH = (
    "results/main_results.csv"
)

def load_config():
    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def append_result(result):
    """Append one result immediately to the CSV."""
    row = pd.DataFrame(
        [result]
    )

    if os.path.exists(
        OUTPUT_PATH
    ):
        row.to_csv(
            OUTPUT_PATH,
            mode="a",
            header=False,
            index=False,
        )
    else:
        row.to_csv(
            OUTPUT_PATH,
            mode="w",
            header=True,
            index=False,
        )


def load_existing_results():
    """load previous main-experiment results."""
    if not os.path.exists(
        OUTPUT_PATH
    ):
        return pd.DataFrame()

    try:
        return pd.read_csv(
            OUTPUT_PATH
        )

    except Exception as exc:
        print(
            "Warning: could not load existing "
            f"results: {exc}"
        )

        return pd.DataFrame()


def result_exists(
    existing_df,
    condition,
    replicate,
    model_name,
):
    if existing_df.empty:
        return False

    required = {
        "condition",
        "replicate",
        "model",
    }

    if not required.issubset(
        existing_df.columns
    ):
        return False

    matches = existing_df[
        (
            existing_df["condition"]
            == condition
        )
        &
        (
            existing_df["replicate"]
            == replicate
        )
        &
        (
            existing_df["model"]
            == model_name
        )
    ]

    return len(matches) > 0


def evaluate_py_sr_expression(
    expression,
    X,
    Y,
    x_max,
    sigma,
    N,
    n_points,
):
    """
    evaluate a discovered PySR expression using the same prediction/interpolation/extrapolation metrics as the MLP.
    """

    from src.metrics import (
        evaluate_function_on_grid,
    )

    import sympy as sp

    x = sp.Symbol(
        "x",
        positive=True,
    )

    expr = sp.sympify(
        expression,
        locals={
            "x0": x,
            "x": x,
        },
    )

    func = sp.lambdify(
        x,
        expr,
        modules=["numpy"],
    )

    X_train = np.asarray(
        X,
        dtype=float,
    ).reshape(-1)

    Y_train = np.asarray(
        Y,
        dtype=float,
    ).reshape(-1)

    train_pred = np.asarray(
        func(X_train),
        dtype=float,
    ).reshape(-1)

    if (
        train_pred.shape != Y_train.shape
        or
        not np.all(
            np.isfinite(train_pred)
        )
    ):
        raise ValueError(
            "PySR expression produced "
            "invalid training predictions."
        )

    training_mse = float(
        np.mean(
            (train_pred - Y_train) ** 2
        )
    )

    interpolation_grid = np.linspace(
        0.0,
        x_max,
        n_points,
    )

    interpolation = evaluate_function_on_grid(
        lambda X_grid: func(
            np.asarray(
                X_grid
            ).reshape(-1)
        ),
        interpolation_grid,
    )

    extrapolation_grid = (
        make_extrapolation_grid(
            x_max,
            lower_factor=2.0,
            upper_factor=5.0,
            n_points=n_points,
        )
    )

    extrapolation = evaluate_function_on_grid(
        lambda X_grid: func(
            np.asarray(
                X_grid
            ).reshape(-1)
        ),
        extrapolation_grid,
    )

    taxonomy_class, taxonomy_name = (
        classify_expression(
            expression,
            x_max=x_max,
            sigma=sigma,
            N=N,
            X=X,
            Y=Y,
        )
    )

    candidate_mse = functional_mse(
        expression,
        x_max=x_max,
    )

    candidate_dkl = (
        candidate_expected_dkl(
            expression,
            x_max=x_max,
            sigma=sigma,
            N=N,
        )
    )

    candidate_error = (
        candidate_decision_error(
            candidate_dkl
        )
    )

    return {
        "training_mse": training_mse,

        "interpolation_mse": (
            interpolation["mse"]
        ),

        "interpolation_max_abs_error": (
            interpolation["max_absolute_error"]
        ),

        "extrapolation_mse": (
            extrapolation["mse"]
        ),

        "extrapolation_max_abs_error": (
            extrapolation["max_absolute_error"]
        ),

        "taxonomy_class": taxonomy_class,
        "taxonomy_name": taxonomy_name,

        "functional_mse": candidate_mse,
        "candidate_dkl": candidate_dkl,
        "candidate_decision_error": candidate_error,
    }

def run_main_experiment(
    limit=None,
):
    os.makedirs(
        "results",
        exist_ok=True,
    )

    config = load_config()

    niterations = config[
        "niterations"
    ]

    maxsize = config[
        "maxsize"
    ]

    replicates = config[
        "replicates"
    ]

    n_points = config[
        "interpolation_points"
    ]

    conditions = config[
        "conditions"
    ]

    existing_df = (
        load_existing_results()
    )

    total_model_runs = (
        len(conditions)
        * replicates
        * 2
    )

    completed_this_run = 0

    print()
    print("=" * 90)
    print("MAIN PREDICTION-vs-LAW-RECOVERY EXPERIMENT")
    print("=" * 90)

    print(
        f"Conditions      : {len(conditions)}"
    )

    print(
        f"Replicates      : {replicates}"
    )

    print(
        f"Models          : PySR + MLP"
    )

    print(
        f"PySR iterations : {niterations}"
    )

    print(
        f"PySR maxsize    : {maxsize}"
    )

    print(
        f"Expected fits   : {total_model_runs}"
    )

    print(
        f"Output          : {OUTPUT_PATH}"
    )

    if limit is not None:
        print(
            f"Run limit       : {limit}"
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

            seed_x = (
                1000 + replicate
            )

            seed_noise = (
                2000 + replicate
            )

            seed_pysr = (
                3000 + replicate
            )

            seed_mlp = (
                4000 + replicate
            )

            X, Y = generate_dataset(
                N=N,
                x_max=x_max,
                sigma=sigma,
                seed_x=seed_x,
                seed_noise=seed_noise,
            )

            if not result_exists(
                existing_df,
                name,
                replicate,
                "PySR",
            ):

                print()
                print(
                    f">>> {name} | "
                    f"replicate={replicate} | "
                    f"PySR"
                )

                start = time.time()

                try:

                    expression, _, _ = (
                        run_pysr(
                            X,
                            Y,
                            seed=seed_pysr,
                            config={
                                "niterations": niterations,
                                "maxsize": maxsize,
                            },
                        )
                    )

                    expression = str(
                        expression
                    )

                    elapsed = (
                        time.time() - start
                    )

                    diagnostics = (
                        evaluate_py_sr_expression(
                            expression,
                            X,
                            Y,
                            x_max=x_max,
                            sigma=sigma,
                            N=N,
                            n_points=n_points,
                        )
                    )

                    result = {
                        "condition": name,
                        "replicate": replicate,
                        "model": "PySR",
                        "N": N,
                        "x_max": x_max,
                        "sigma": sigma,
                        "theoretical_dkl": theoretical_dkl,
                        "dataset_seed_x": seed_x,
                        "dataset_seed_noise": seed_noise,
                        "model_seed": seed_pysr,
                        "runtime_seconds": elapsed,
                        "runtime_minutes": elapsed / 60.0,
                        "expression": expression,
                        **diagnostics,
                        "error": "",
                    }

                except Exception as exc:

                    elapsed = (
                        time.time() - start
                    )

                    result = {
                        "condition": name,
                        "replicate": replicate,
                        "model": "PySR",
                        "N": N,
                        "x_max": x_max,
                        "sigma": sigma,
                        "theoretical_dkl": theoretical_dkl,
                        "dataset_seed_x": seed_x,
                        "dataset_seed_noise": seed_noise,
                        "model_seed": seed_pysr,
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
                        "error": repr(exc),
                    }

                append_result(
                    result
                )

                print(
                    "Saved PySR result."
                )

                completed_this_run += 1

                if limit is not None and (
                    completed_this_run >= limit
                ):
                    return

            if not result_exists(
                existing_df,
                name,
                replicate,
                "MLP",
            ):

                print()
                print(
                    f">>> {name} | "
                    f"replicate={replicate} | "
                    f"MLP"
                )

                start = time.time()

                try:

                    model = fit_mlp(
                        X,
                        Y,
                        seed=seed_mlp,
                    )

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
                        "error": "",
                    }

                except Exception as exc:

                    elapsed = (
                        time.time() - start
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
                        "error": repr(exc),
                    }

                append_result(
                    result
                )

                print(
                    "Saved MLP result."
                )

                completed_this_run += 1

                if limit is not None and (
                    completed_this_run >= limit
                ):
                    return

    print()
    print("=" * 90)
    print("MAIN EXPERIMENT COMPLETE")
    print("=" * 90)

    if os.path.exists(
        OUTPUT_PATH
    ):
        final_df = pd.read_csv(
            OUTPUT_PATH
        )

        print(
            f"Saved/recorded rows: "
            f"{len(final_df)}"
        )

        print()
        print(
            final_df.to_string(
                index=False
            )
        )

    print("=" * 90)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run the prediction-vs-law-recovery "
            "experiment."
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of new model fits "
            "to execute. Useful for the initial "
            "end-to-end test."
        ),
    )

    args = parser.parse_args()

    run_main_experiment(
        limit=args.limit
    )