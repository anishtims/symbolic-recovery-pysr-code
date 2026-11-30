"""
500-iteration robustness calibration.
why: test whether the candidate 500-iteration PySR budget remains stable across independent dataset realizations and independent
PySR random seeds.

design: 
3 information conditions
x 3 independent dataset realizations
x 2 independent PySR seeds
= 18 runs

the search budget is fixed at 500 iterations. this experiment does not attempt to optimize the search budget (already done in
calibrate_budget.py).
results are saved after every completed run.
"""

import os
import time

import numpy as np
import pandas as pd

from src.datasets import generate_dataset
from src.symbolic_recovery import run_pysr
from src.equivalence import (
    classify_expression,
    candidate_expected_dkl,
    candidate_decision_error,
    functional_mse,
)

CONDITIONS = [
    {
        "name": "Condition A",
        "N": 100,
        "x_max": 0.50,
        "sigma": 0.01,
    },
    {
        "name": "Condition B",
        "N": 100,
        "x_max": 1.00,
        "sigma": 0.02,
    },
    {
        "name": "Condition C",
        "N": 100,
        "x_max": 2.00,
        "sigma": 0.05,
    },
]

NITERATIONS = 500
MAXSIZE = 15

DATASET_SEEDS = [
    (101, 201),
    (202, 302),
    (303, 403),
]

PYSR_SEEDS = [
    11,
    22,
]

OUTPUT_PATH = (
    "results/robustness_calibration.csv"
)

def compute_training_mse(
    model,
    X,
    Y,
):
    try:
        y_pred = np.asarray(
            model.predict(X),
            dtype=float,
        ).reshape(-1)

        y_true = np.asarray(
            Y,
            dtype=float,
        ).reshape(-1)

        if y_pred.shape != y_true.shape:
            return np.inf

        if not np.all(
            np.isfinite(y_pred)
        ):
            return np.inf

        return float(
            np.mean(
                (y_pred - y_true) ** 2
            )
        )

    except Exception:
        return np.inf


def load_existing_results():
    """load completed robustness rows if present."""
    if not os.path.exists(
        OUTPUT_PATH
    ):
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            OUTPUT_PATH
        )

        print(
            f"Found {len(df)} existing "
            "robustness row(s)."
        )

        return df

    except Exception as exc:
        print(
            "Warning: unable to read existing "
            f"robustness file: {exc}"
        )

        return pd.DataFrame()


def run_already_completed(
    existing_df,
    condition,
    seed_x,
    seed_noise,
    pysr_seed,
):
    """check whether one robustness run is already saved."""

    if existing_df.empty:
        return False

    required = {
        "condition",
        "dataset_seed_x",
        "dataset_seed_noise",
        "pysr_seed",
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
            existing_df["dataset_seed_x"]
            == seed_x
        )
        &
        (
            existing_df["dataset_seed_noise"]
            == seed_noise
        )
        &
        (
            existing_df["pysr_seed"]
            == pysr_seed
        )
    ]

    return len(matches) > 0


def append_result(result):
    """append one completed run immediately."""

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

def run_robustness_calibration():

    os.makedirs(
        "results",
        exist_ok=True,
    )

    existing_df = (
        load_existing_results()
    )

    total_runs = (
        len(CONDITIONS)
        * len(DATASET_SEEDS)
        * len(PYSR_SEEDS)
    )

    print()
    print("=" * 90)
    print("500-ITERATION ROBUSTNESS CALIBRATION")
    print("=" * 90)

    print(
        f"Conditions       : {len(CONDITIONS)}"
    )
    print(
        f"Dataset seeds    : {len(DATASET_SEEDS)}"
    )
    print(
        f"PySR seeds       : {len(PYSR_SEEDS)}"
    )
    print(
        f"Total runs       : {total_runs}"
    )
    print(
        f"Search budget    : {NITERATIONS}"
    )
    print(
        f"Maxsize          : {MAXSIZE}"
    )
    print(
        f"Output           : {OUTPUT_PATH}"
    )

    print("=" * 90)

    for cond in CONDITIONS:

        name = cond["name"]
        N = cond["N"]
        x_max = cond["x_max"]
        sigma = cond["sigma"]

        print()
        print("-" * 90)
        print(
            f"{name} | "
            f"N={N} | "
            f"X_max={x_max} | "
            f"sigma={sigma}"
        )
        print("-" * 90)

        for seed_x, seed_noise in DATASET_SEEDS:

            X, Y = generate_dataset(
                N=N,
                x_max=x_max,
                sigma=sigma,
                seed_x=seed_x,
                seed_noise=seed_noise,
            )

            for pysr_seed in PYSR_SEEDS:

                if run_already_completed(
                    existing_df,
                    name,
                    seed_x,
                    seed_noise,
                    pysr_seed,
                ):
                    print(
                        f"SKIPPING {name} | "
                        f"X seed={seed_x} | "
                        f"noise seed={seed_noise} | "
                        f"PySR seed={pysr_seed}"
                    )
                    continue

                print()
                print(
                    f">>> {name} | "
                    f"dataset=({seed_x},{seed_noise}) | "
                    f"PySR={pysr_seed}"
                )

                config = {
                    "niterations": NITERATIONS,
                    "maxsize": MAXSIZE,
                }

                start = time.time()

                try:

                    best_expr, pareto, model = (
                        run_pysr(
                            X,
                            Y,
                            seed=pysr_seed,
                            config=config,
                        )
                    )

                except KeyboardInterrupt:

                    print()
                    print(
                        "Robustness calibration "
                        "interrupted by user."
                    )

                    print(
                        "All completed rows remain saved."
                    )

                    return

                except Exception as exc:

                    runtime = time.time() - start

                    error_result = {
                        "condition": name,
                        "x_max": x_max,
                        "sigma": sigma,
                        "N": N,
                        "niterations": NITERATIONS,
                        "dataset_seed_x": seed_x,
                        "dataset_seed_noise": seed_noise,
                        "pysr_seed": pysr_seed,
                        "runtime_seconds": runtime,
                        "runtime_minutes": (
                            runtime / 60.0
                        ),
                        "expression": "",
                        "taxonomy_class": np.nan,
                        "taxonomy_name": "RUN_ERROR",
                        "training_mse": np.nan,
                        "functional_mse": np.nan,
                        "candidate_dkl": np.nan,
                        "candidate_decision_error": np.nan,
                        "error": repr(exc),
                    }

                    append_result(
                        error_result
                    )

                    print(
                        f"PySR error: {exc}"
                    )

                    continue

                runtime = (
                    time.time() - start
                )

                expression_str = str(
                    best_expr
                )

                taxonomy_class, taxonomy_name = (
                    classify_expression(
                        expression_str,
                        x_max=x_max,
                        sigma=sigma,
                        N=N,
                        X=X,
                        Y=Y,
                    )
                )

                training_mse = (
                    compute_training_mse(
                        model,
                        X,
                        Y,
                    )
                )

                candidate_mse = (
                    functional_mse(
                        expression_str,
                        x_max=x_max,
                    )
                )

                candidate_dkl = (
                    candidate_expected_dkl(
                        expression_str,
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

                result = {
                    "condition": name,
                    "x_max": x_max,
                    "sigma": sigma,
                    "N": N,
                    "niterations": NITERATIONS,
                    "dataset_seed_x": seed_x,
                    "dataset_seed_noise": seed_noise,
                    "pysr_seed": pysr_seed,
                    "runtime_seconds": runtime,
                    "runtime_minutes": (
                        runtime / 60.0
                    ),
                    "expression": expression_str,
                    "taxonomy_class": taxonomy_class,
                    "taxonomy_name": taxonomy_name,
                    "training_mse": training_mse,
                    "functional_mse": candidate_mse,
                    "candidate_dkl": candidate_dkl,
                    "candidate_decision_error": (
                        candidate_error
                    ),
                    "error": "",
                }

                print(
                    f"Iterations : {NITERATIONS}"
                )
                print(
                    f"Runtime    : "
                    f"{runtime:.2f} s "
                    f"({runtime / 60.0:.2f} min)"
                )
                print(
                    f"Expression : "
                    f"{expression_str}"
                )
                print(
                    f"Taxonomy   : "
                    f"{taxonomy_class} "
                    f"({taxonomy_name})"
                )
                print(
                    f"Train MSE  : "
                    f"{training_mse:.10g}"
                )
                print(
                    f"Function MSE: "
                    f"{candidate_mse:.10g}"
                )
                print(
                    f"Candidate D_KL: "
                    f"{candidate_dkl:.10g}"
                )
                print(
                    f"Decision error: "
                    f"{candidate_error:.10g}"
                )

                append_result(
                    result
                )

                if existing_df.empty:
                    existing_df = pd.DataFrame(
                        [result]
                    )
                else:
                    existing_df = pd.concat(
                        [
                            existing_df,
                            pd.DataFrame(
                                [result]
                            ),
                        ],
                        ignore_index=True,
                    )

                print(
                    "Saved completed run."
                )

    print()
    print("=" * 90)
    print("ROBUSTNESS CALIBRATION COMPLETE")
    print("=" * 90)

    if os.path.exists(
        OUTPUT_PATH
    ):

        final_df = pd.read_csv(
            OUTPUT_PATH
        )

        print(
            f"Recorded rows: "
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
    run_robustness_calibration()