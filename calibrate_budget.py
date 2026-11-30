"""
PySR search-budget calibration.
why: to determine how much PySR search budget is required before the selected expression stabilizes.

design: for each condition, one fixed dataset is generated and evaluated with four search budgets:
    500, 1000, 2500, 5000
the same dataset and PySR seed are used for every budget.

results are saved immediately after every completed run.
"""

import os
import time

import numpy as np
import pandas as pd

from src.datasets import generate_dataset
from src.symbolic_recovery import run_pysr
from src.equivalence import classify_expression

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

BUDGETS = [
    500,
    1000,
    2500,
    5000,
]

SEED_X = 42
SEED_NOISE = 42
SEED_PYSR = 42

MAXSIZE = 15

OUTPUT_PATH = "results/budget_calibration.csv"

def compute_training_mse(model, X, Y):
    """Compute empirical training-set MSE."""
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

        if not np.all(np.isfinite(y_pred)):
            return np.inf

        return float(
            np.mean((y_pred - y_true) ** 2)
        )

    except Exception:
        return np.inf

def extract_selected_metadata(pareto):
    """
    extract complexity, loss, and score for the equation selected by the score-based model-selection rule.

    returns complexity, loss, score
    """

    complexity = np.nan
    loss = np.nan
    score = np.nan

    try:
        required = {"score", "complexity", "loss"}

        if not required.issubset(
            set(pareto.columns)
        ):
            return complexity, loss, score

        # model_selection="score" means the selected equation is the equation with the highest score.
        idx = pareto["score"].idxmax()

        row = pareto.loc[idx]

        complexity = float(
            row["complexity"]
        )

        loss = float(
            row["loss"]
        )

        score = float(
            row["score"]
        )

    except Exception as exc:
        print(
            "Warning: could not extract PySR "
            f"metadata: {exc}"
        )

    return complexity, loss, score

def load_existing_results():
    """load previously completed calibration rows."""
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
            "calibration row(s)."
        )

        return df

    except Exception as exc:
        print(
            "Warning: could not read existing "
            f"calibration file: {exc}"
        )

        return pd.DataFrame()


def run_already_completed(
    existing_df,
    condition,
    niterations,
):
    """return True when a condition/budget pair is already saved."""

    if existing_df.empty:
        return False

    required = {
        "condition",
        "niterations",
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
            existing_df["niterations"]
            == niterations
        )
    ]

    return len(matches) > 0


def append_result(result):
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

def run_budget_calibration():

    os.makedirs(
        "results",
        exist_ok=True,
    )

    existing_df = (
        load_existing_results()
    )

    print()
    print("=" * 90)
    print("PySR SEARCH-BUDGET CALIBRATION")
    print("=" * 90)

    print(
        f"Conditions       : {len(CONDITIONS)}"
    )
    print(
        f"Budgets          : {BUDGETS}"
    )
    print(
        f"Total run pairs  : "
        f"{len(CONDITIONS) * len(BUDGETS)}"
    )
    print(
        f"Dataset seeds    : "
        f"X={SEED_X}, noise={SEED_NOISE}"
    )
    print(
        f"PySR seed        : {SEED_PYSR}"
    )
    print(
        "Reference budget : 5000 iterations"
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

        X, Y = generate_dataset(
            N=N,
            x_max=x_max,
            sigma=sigma,
            seed_x=SEED_X,
            seed_noise=SEED_NOISE,
        )

        for niterations in BUDGETS:

            if run_already_completed(
                existing_df,
                name,
                niterations,
            ):
                print(
                    f"SKIPPING {name} / "
                    f"{niterations}: already complete."
                )
                continue

            print()
            print(
                f">>> Running {name} "
                f"with {niterations} iterations"
            )

            config = {
                "niterations": niterations,
                "maxsize": MAXSIZE,
            }

            start = time.time()

            try:
                best_expr, pareto, model = (
                    run_pysr(
                        X,
                        Y,
                        seed=SEED_PYSR,
                        config=config,
                    )
                )

            except KeyboardInterrupt:
                print()
                print(
                    "Calibration interrupted by user."
                )
                print(
                    "All previously completed rows "
                    "remain saved."
                )
                return

            except Exception as exc:
                runtime = time.time() - start

                error_result = {
                    "condition": name,
                    "x_max": x_max,
                    "sigma": sigma,
                    "N": N,
                    "dataset_seed_x": SEED_X,
                    "dataset_seed_noise": SEED_NOISE,
                    "pysr_seed": SEED_PYSR,
                    "niterations": niterations,
                    "reference_budget": (
                        niterations == 5000
                    ),
                    "runtime_seconds": runtime,
                    "runtime_minutes": runtime / 60.0,
                    "expression": "",
                    "taxonomy_class": np.nan,
                    "taxonomy_name": "RUN_ERROR",
                    "training_mse": np.nan,
                    "complexity": np.nan,
                    "loss": np.nan,
                    "score": np.nan,
                    "error": repr(exc),
                }

                append_result(
                    error_result
                )

                print(
                    f"PySR error: {exc}"
                )

                continue

            runtime = time.time() - start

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

            complexity, loss, score = (
                extract_selected_metadata(
                    pareto
                )
            )

            result = {
                "condition": name,
                "x_max": x_max,
                "sigma": sigma,
                "N": N,
                "dataset_seed_x": SEED_X,
                "dataset_seed_noise": SEED_NOISE,
                "pysr_seed": SEED_PYSR,
                "niterations": niterations,
                "reference_budget": (
                    niterations == 5000
                ),
                "runtime_seconds": runtime,
                "runtime_minutes": runtime / 60.0,
                "expression": expression_str,
                "taxonomy_class": taxonomy_class,
                "taxonomy_name": taxonomy_name,
                "training_mse": training_mse,
                "complexity": complexity,
                "loss": loss,
                "score": score,
                "error": "",
            }

            print(
                f"Iterations : {niterations}"
            )
            print(
                f"Runtime    : {runtime:.2f} s "
                f"({runtime / 60.0:.2f} min)"
            )
            print(
                f"Expression : {expression_str}"
            )
            print(
                f"Taxonomy   : "
                f"{taxonomy_class} "
                f"({taxonomy_name})"
            )
            print(
                f"Train MSE  : {training_mse:.10g}"
            )
            print(
                f"Complexity : {complexity}"
            )
            print(
                f"Loss       : {loss}"
            )
            print(
                f"Score      : {score}"
            )
            print(
                f"Reference  : "
                f"{niterations == 5000}"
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
    print("CALIBRATION COMPLETE")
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
    run_budget_calibration()