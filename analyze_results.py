"""
input
results/final_results.csv

outputs:
results/condition_summary.csv
results/recovery_statistics.csv
results/model_comparison_statistics.csv
results/recovered_parameters.csv
results/bootstrap_statistics.csv

figures/
    recovery_vs_dkl.png
    interpolation_mse.png
    extrapolation_mse.png
    normalized_prediction_error.png
    recovered_parameter_b.png
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

INPUT_PATH = ROOT / "results" / "final_results.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

N_BOOT = 10000
BOOTSTRAP_SEED = 20260915

# standard normal 97.5th percentile.
Z_95 = 1.959963984540054

CONDITION_ORDER = [
    "Condition A (Info-Limited)",
    "Condition B (Transition)",
    "Condition C (Info-Rich)",
]

MODEL_ORDER = [
    "PySR",
    "MLP",
]

COMPARISON_METRICS = [
    "training_mse",
    "interpolation_mse",
    "extrapolation_mse",
]

def wilson_interval(
    successes: int,
    total: int,
):
    """
    95% Wilson score confidence interval for a binomial proportion.
    interval is clipped to [0, 1] to avoid tiny floating-point violations at exactly 0 or 1.
    """

    if total == 0:
        return np.nan, np.nan

    p = successes / total

    z = Z_95
    z2 = z**2

    denominator = (
        1.0
        + z2 / total
    )

    center = (
        p
        + z2 / (2.0 * total)
    ) / denominator

    half_width = (
        z
        * math.sqrt(
            (
                p * (1.0 - p)
                / total
            )
            + (
                z2
                / (4.0 * total**2)
            )
        )
        / denominator
    )

    low = max(
        0.0,
        center - half_width,
    )

    high = min(
        1.0,
        center + half_width,
    )

    return (
        low,
        high,
    )


def bootstrap_statistic(
    values,
    statistic,
    rng,
    n_boot=N_BOOT,
):
    """
    nonparametric bootstrap estimate and 95% percentile CI.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return (
            np.nan,
            np.nan,
            np.nan,
        )

    observed = float(
        statistic(values)
    )

    indices = rng.integers(
        0,
        len(values),
        size=(
            n_boot,
            len(values),
        ),
    )

    samples = values[
        indices
    ]

    bootstrap_values = np.apply_along_axis(
        statistic,
        axis=1,
        arr=samples,
    )

    lower, upper = np.percentile(
        bootstrap_values,
        [2.5, 97.5],
    )

    return (
        observed,
        float(lower),
        float(upper),
    )


def paired_bootstrap_difference(
    a,
    b,
    statistic=np.median,
    rng=None,
    n_boot=N_BOOT,
):
    """
    paired nonparametric bootstrap for the difference a - b.
    """

    if rng is None:
        rng = np.random.default_rng(
            BOOTSTRAP_SEED
        )

    a = np.asarray(
        a,
        dtype=float,
    )

    b = np.asarray(
        b,
        dtype=float,
    )

    if len(a) != len(b):
        raise ValueError(
            "Paired arrays must have equal length."
        )

    if not (
        np.all(np.isfinite(a))
        and np.all(np.isfinite(b))
    ):
        raise ValueError(
            "Paired bootstrap received non-finite values."
        )

    differences = a - b

    observed = float(
        statistic(differences)
    )

    indices = rng.integers(
        0,
        len(differences),
        size=(
            n_boot,
            len(differences),
        ),
    )

    samples = differences[
        indices
    ]

    bootstrap_values = np.apply_along_axis(
        statistic,
        axis=1,
        arr=samples,
    )

    lower, upper = np.percentile(
        bootstrap_values,
        [2.5, 97.5],
    )

    return (
        observed,
        float(lower),
        float(upper),
    )


def exact_wilcoxon_signed_rank_pvalue(
    differences,
):
    """
    exact two-sided Wilcoxon signed-rank p-value by enumerating all possible sign assignments.
    useful here because each condition has only 10 paired replicates.
    zero differences are discarded, as in the usual Wilcoxon signed-rank procedure.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    differences = differences[
        ~np.isclose(
            differences,
            0.0,
        )
    ]

    n = len(differences)

    if n == 0:
        return np.nan

    absolute = np.abs(
        differences
    )

    order = np.argsort(
        absolute
    )

    sorted_abs = absolute[
        order
    ]

    ranks = np.empty(
        n,
        dtype=float,
    )

    i = 0

    while i < n:

        j = i + 1

        while (
            j < n
            and np.isclose(
                sorted_abs[j],
                sorted_abs[i],
            )
        ):
            j += 1

        average_rank = (
            (i + 1) + j
        ) / 2.0

        ranks[
            order[i:j]
        ] = average_rank

        i = j

    observed_signed_sum = np.sum(
        np.sign(
            differences
        )
        * ranks
    )

    observed_abs_statistic = abs(
        observed_signed_sum
    )

    possible_statistics = []

    for signs in product(
        [-1.0, 1.0],
        repeat=n,
    ):

        signed_sum = np.sum(
            np.asarray(
                signs
            )
            * ranks
        )

        possible_statistics.append(
            abs(signed_sum)
        )

    possible_statistics = np.asarray(
        possible_statistics
    )

    p_value = (
        np.mean(
            possible_statistics
            >= (
                observed_abs_statistic
                - 1e-12
            )
        )
    )

    return float(
        min(
            1.0,
            p_value,
        )
    )


def safe_wilcoxon(
    a,
    b,
):
    a = np.asarray(
        a,
        dtype=float,
    )

    b = np.asarray(
        b,
        dtype=float,
    )

    if len(a) != len(b):
        raise ValueError(
            "Wilcoxon inputs must have equal length."
        )

    finite = (
        np.isfinite(a)
        & np.isfinite(b)
    )

    a = a[finite]
    b = b[finite]

    if len(a) == 0:
        return (
            np.nan,
            np.nan,
        )

    differences = a - b

    if np.allclose(
        differences,
        0.0,
    ):
        return (
            0.0,
            1.0,
        )

    nonzero = differences[
        ~np.isclose(
            differences,
            0.0,
        )
    ]

    absolute = np.abs(
        nonzero
    )

    order = np.argsort(
        absolute
    )

    ranks = np.empty(
        len(nonzero),
        dtype=float,
    )

    sorted_abs = absolute[
        order
    ]

    i = 0

    while i < len(nonzero):

        j = i + 1

        while (
            j < len(nonzero)
            and np.isclose(
                sorted_abs[j],
                sorted_abs[i],
            )
        ):
            j += 1

        average_rank = (
            (i + 1) + j
        ) / 2.0

        ranks[
            order[i:j]
        ] = average_rank

        i = j

    statistic = float(
        np.sum(
            ranks[
                nonzero > 0
            ]
        )
    )

    p_value = exact_wilcoxon_signed_rank_pvalue(
        differences
    )

    return (
        statistic,
        p_value,
    )


def holm_adjust(
    p_values,
):
    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        len(p_values),
        np.nan,
        dtype=float,
    )

    finite_mask = np.isfinite(
        p_values
    )

    finite_indices = np.where(
        finite_mask
    )[0]

    if len(finite_indices) == 0:
        return adjusted

    finite_p = p_values[
        finite_indices
    ]

    order = np.argsort(
        finite_p
    )

    sorted_p = finite_p[
        order
    ]

    m = len(sorted_p)

    sorted_adjusted = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for i, p in enumerate(
        sorted_p
    ):

        adjusted_value = (
            (m - i) * p
        )

        running_max = max(
            running_max,
            adjusted_value,
        )

        sorted_adjusted[i] = min(
            running_max,
            1.0,
        )

    restored = np.empty(
        m,
        dtype=float,
    )

    restored[
        order
    ] = sorted_adjusted

    adjusted[
        finite_indices
    ] = restored

    return adjusted


def extract_rational_b(
    expression,
):

    if not isinstance(
        expression,
        str,
    ):
        return np.nan

    pattern = (
        r"x0\s*/\s*"
        r"\(\s*x0\s*\+\s*"
        r"([0-9eE+\-.]+)"
        r"\s*\)"
    )

    match = re.search(
        pattern,
        expression,
    )

    if match is None:
        return np.nan

    try:
        return float(
            match.group(1)
        )
    except ValueError:
        return np.nan


def summarize_metric(
    values,
):
    """
    Descriptive summary statistics.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "q1": np.nan,
            "q3": np.nan,
        }

    return {
        "n": len(values),
        "mean": float(
            np.mean(values)
        ),
        "median": float(
            np.median(values)
        ),
        "std": float(
            np.std(
                values,
                ddof=1,
            )
        ) if len(values) > 1 else 0.0,
        "q1": float(
            np.percentile(
                values,
                25,
            )
        ),
        "q3": float(
            np.percentile(
                values,
                75,
            )
        ),
    }

print()
print("=" * 90)
print("PHYSICAL-LAW IDENTIFIABILITY ANALYSIS")
print("=" * 90)

df = pd.read_csv(
    INPUT_PATH
)

print(
    f"Loaded {len(df)} rows from "
    f"{INPUT_PATH}"
)

if len(df) != 60:
    raise RuntimeError(
        f"Expected 60 rows; found {len(df)}."
    )

if set(df["model"]) != {
    "PySR",
    "MLP",
}:

    raise RuntimeError(
        "Expected exactly PySR and MLP models."
    )

duplicate_count = (
    df.groupby(
        [
            "condition",
            "replicate",
            "model",
        ]
    )
    .size()
)

if (duplicate_count != 1).any():

    raise RuntimeError(
        "Duplicate condition/replicate/model "
        "rows detected."
    )

if not df["condition"].isin(
    CONDITION_ORDER
).all():

    raise RuntimeError(
        "Unexpected condition label found."
    )

if set(
    df["replicate"].astype(int)
) != set(range(10)):

    raise RuntimeError(
        "Expected replicates 0 through 9."
    )

mlp_validation = df[
    df["model"] == "MLP"
].copy()

if len(mlp_validation) != 30:
    raise RuntimeError(
        "Expected exactly 30 MLP rows."
    )

converged_values = (
    mlp_validation["converged"]
    .astype("boolean")
    .fillna(False)
    .astype(bool)
)

if not converged_values.all():

    raise RuntimeError(
        "Not all MLP rows are marked converged."
    )

if (
    mlp_validation["warning"]
    .fillna("")
    .astype(str)
    .str.strip()
    != ""
).any():

    raise RuntimeError(
        "MLP convergence warnings remain."
    )

if (
    df["error"]
    .fillna("")
    .astype(str)
    .str.strip()
    != ""
).any():

    raise RuntimeError(
        "Errors remain in final_results.csv."
    )

print(
    "Dataset validation: PASS"
)

pysr = df[
    df["model"] == "PySR"
].copy()

mlp = df[
    df["model"] == "MLP"
].copy()

condition_rows = []

for condition in CONDITION_ORDER:

    subset = df[
        df["condition"] == condition
    ]

    dkl = float(
        subset["theoretical_dkl"].iloc[0]
    )

    x_max = float(
        subset["x_max"].iloc[0]
    )

    sigma = float(
        subset["sigma"].iloc[0]
    )

    noise_variance = (
        sigma**2
    )

    for model in MODEL_ORDER:

        m = subset[
            subset["model"] == model
        ]

        train = summarize_metric(
            m["training_mse"]
        )

        interp = summarize_metric(
            m["interpolation_mse"]
        )

        extra = summarize_metric(
            m["extrapolation_mse"]
        )

        condition_rows.append(
            {
                "condition": condition,
                "model": model,
                "n": len(m),
                "theoretical_dkl": dkl,
                "x_max": x_max,
                "sigma": sigma,
                "noise_variance": noise_variance,

                "training_mse_mean": train["mean"],
                "training_mse_median": train["median"],
                "training_mse_q1": train["q1"],
                "training_mse_q3": train["q3"],

                "interpolation_mse_mean": interp["mean"],
                "interpolation_mse_median": interp["median"],
                "interpolation_mse_q1": interp["q1"],
                "interpolation_mse_q3": interp["q3"],

                "extrapolation_mse_mean": extra["mean"],
                "extrapolation_mse_median": extra["median"],
                "extrapolation_mse_q1": extra["q1"],
                "extrapolation_mse_q3": extra["q3"],

                "interpolation_mse_over_noise_mean": float(
                    np.mean(
                        m["interpolation_mse"]
                        / noise_variance
                    )
                ),

                "extrapolation_mse_over_noise_mean": float(
                    np.mean(
                        m["extrapolation_mse"]
                        / noise_variance
                    )
                ),
            }
        )

condition_summary = pd.DataFrame(
    condition_rows
)

condition_summary.to_csv(
    RESULTS_DIR
    / "condition_summary.csv",
    index=False,
)

recovery_rows = []

for condition in CONDITION_ORDER:

    m = pysr[
        pysr["condition"] == condition
    ]

    total = len(m)

    exact = int(
        (
            m["taxonomy_name"]
            == "Exact Symbolic"
        ).sum()
    )

    structural = int(
        m["taxonomy_name"].isin(
            [
                "Exact Symbolic",
                "Structural",
            ]
        ).sum()
    )

    observational = int(
        (
            m["taxonomy_name"]
            == "Observational"
        ).sum()
    )

    predictive = int(
        (
            m["taxonomy_name"]
            == "Predictive"
        ).sum()
    )

    failure = int(
        (
            m["taxonomy_name"]
            == "Structural Failure"
        ).sum()
    )

    exact_low, exact_high = (
        wilson_interval(
            exact,
            total,
        )
    )

    structural_low, structural_high = (
        wilson_interval(
            structural,
            total,
        )
    )

    candidate_dkl_summary = summarize_metric(
        m["candidate_dkl"]
    )

    recovery_rows.append(
        {
            "condition": condition,
            "theoretical_dkl": float(
                m["theoretical_dkl"].iloc[0]
            ),
            "n": total,

            "exact_count": exact,
            "exact_rate": exact / total,
            "exact_rate_ci_low": exact_low,
            "exact_rate_ci_high": exact_high,

            "structural_family_count": structural,
            "structural_family_rate": structural / total,
            "structural_family_ci_low": structural_low,
            "structural_family_ci_high": structural_high,

            "observational_count": observational,
            "observational_rate": observational / total,

            "predictive_count": predictive,
            "predictive_rate": predictive / total,

            "failure_count": failure,
            "failure_rate": failure / total,

            "candidate_dkl_mean": candidate_dkl_summary["mean"],
            "candidate_dkl_median": candidate_dkl_summary["median"],
            "candidate_dkl_q1": candidate_dkl_summary["q1"],
            "candidate_dkl_q3": candidate_dkl_summary["q3"],
        }
    )

recovery_statistics = pd.DataFrame(
    recovery_rows
)

recovery_statistics.to_csv(
    RESULTS_DIR
    / "recovery_statistics.csv",
    index=False,
)

comparison_rows = []

rng = np.random.default_rng(
    BOOTSTRAP_SEED
)

for condition in CONDITION_ORDER:

    p = (
        pysr[
            pysr["condition"] == condition
        ]
        .sort_values("replicate")
        .reset_index(drop=True)
    )

    m = (
        mlp[
            mlp["condition"] == condition
        ]
        .sort_values("replicate")
        .reset_index(drop=True)
    )

    if not np.array_equal(
        p["replicate"].to_numpy(),
        m["replicate"].to_numpy(),
    ):

        raise RuntimeError(
            f"Replicate mismatch in {condition}."
        )

    for metric in COMPARISON_METRICS:

        p_values = p[
            metric
        ].to_numpy(
            dtype=float
        )

        m_values = m[
            metric
        ].to_numpy(
            dtype=float
        )

        statistic, p_value = (
            safe_wilcoxon(
                p_values,
                m_values,
            )
        )

        median_difference, ci_low, ci_high = (
            paired_bootstrap_difference(
                p_values,
                m_values,
                statistic=np.median,
                rng=rng,
            )
        )

        mean_difference, mean_ci_low, mean_ci_high = (
            paired_bootstrap_difference(
                p_values,
                m_values,
                statistic=np.mean,
                rng=rng,
            )
        )

        ratio = (
            p_values
            / m_values
        )

        valid_ratio = (
            np.isfinite(ratio)
            & (ratio > 0)
        )

        ratio = ratio[
            valid_ratio
        ]

        log_ratio = np.log10(
            ratio
        )

        (
            log_ratio_median,
            log_low,
            log_high,
        ) = bootstrap_statistic(
            log_ratio,
            np.median,
            rng,
        )

        comparison_rows.append(
            {
                "condition": condition,
                "metric": metric,
                "n_pairs": len(p_values),

                "pysr_median": float(
                    np.median(p_values)
                ),

                "mlp_median": float(
                    np.median(m_values)
                ),

                "pysr_mean": float(
                    np.mean(p_values)
                ),

                "mlp_mean": float(
                    np.mean(m_values)
                ),

                "paired_wilcoxon_statistic": statistic,
                "paired_wilcoxon_pvalue": p_value,

                "median_difference_pysr_minus_mlp": (
                    median_difference
                ),
                "median_difference_ci_low": ci_low,
                "median_difference_ci_high": ci_high,

                "mean_difference_pysr_minus_mlp": (
                    mean_difference
                ),
                "mean_difference_ci_low": mean_ci_low,
                "mean_difference_ci_high": mean_ci_high,

                "median_ratio_pysr_to_mlp": (
                    10.0 ** log_ratio_median
                ),
                "median_ratio_ci_low": (
                    10.0 ** log_low
                ),
                "median_ratio_ci_high": (
                    10.0 ** log_high
                ),

                "median_log10_ratio_pysr_to_mlp": (
                    log_ratio_median
                ),
                "median_log10_ratio_ci_low": log_low,
                "median_log10_ratio_ci_high": log_high,

                "fraction_pysr_better": float(
                    np.mean(
                        p_values
                        < m_values
                    )
                ),
            }
        )

comparison_statistics = pd.DataFrame(
    comparison_rows
)

comparison_statistics[
    "holm_adjusted_pvalue"
] = holm_adjust(
    comparison_statistics[
        "paired_wilcoxon_pvalue"
    ].to_numpy(
        dtype=float
    )
)

comparison_statistics[
    "holm_significant_0_05"
] = (
    comparison_statistics[
        "holm_adjusted_pvalue"
    ]
    < 0.05
)

comparison_statistics.to_csv(
    RESULTS_DIR
    / "model_comparison_statistics.csv",
    index=False,
)

bootstrap_rows = []

rng = np.random.default_rng(
    BOOTSTRAP_SEED + 1
)

for condition in CONDITION_ORDER:

    for model in MODEL_ORDER:

        subset = df[
            (
                df["condition"]
                == condition
            )
            &
            (
                df["model"]
                == model
            )
        ]

        for metric in COMPARISON_METRICS:

            values = subset[
                metric
            ].to_numpy(
                dtype=float
            )

            (
                mean_value,
                mean_low,
                mean_high,
            ) = bootstrap_statistic(
                values,
                np.mean,
                rng,
            )

            (
                median_value,
                median_low,
                median_high,
            ) = bootstrap_statistic(
                values,
                np.median,
                rng,
            )

            bootstrap_rows.append(
                {
                    "condition": condition,
                    "model": model,
                    "metric": metric,

                    "mean": mean_value,
                    "mean_ci_low": mean_low,
                    "mean_ci_high": mean_high,

                    "median": median_value,
                    "median_ci_low": median_low,
                    "median_ci_high": median_high,
                }
            )

bootstrap_statistics = pd.DataFrame(
    bootstrap_rows
)

bootstrap_statistics.to_csv(
    RESULTS_DIR
    / "bootstrap_statistics.csv",
    index=False,
)

pysr_c = pysr[
    pysr["condition"]
    == "Condition C (Info-Rich)"
].copy()

pysr_c["recovered_b"] = (
    pysr_c["expression"]
    .apply(
        extract_rational_b
    )
)

pysr_c["b_error"] = (
    pysr_c["recovered_b"]
    - 1.0
)

pysr_c["abs_b_error"] = (
    np.abs(
        pysr_c["b_error"]
    )
)

parameter_table = pysr_c[
    [
        "replicate",
        "expression",
        "taxonomy_name",
        "recovered_b",
        "b_error",
        "abs_b_error",
        "candidate_dkl",
        "interpolation_mse",
        "extrapolation_mse",
    ]
].sort_values(
    "replicate"
)

parameter_table.to_csv(
    RESULTS_DIR
    / "recovered_parameters.csv",
    index=False,
)

print()
print("=" * 90)
print("RECOVERY SUMMARY")
print("=" * 90)

print(
    recovery_statistics[
        [
            "condition",
            "theoretical_dkl",
            "exact_count",
            "exact_rate",
            "structural_family_count",
            "structural_family_rate",
            "failure_count",
            "failure_rate",
            "candidate_dkl_median",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 90)
print("MODEL COMPARISON SUMMARY")
print("=" * 90)

for condition in CONDITION_ORDER:

    subset = comparison_statistics[
        comparison_statistics[
            "condition"
        ] == condition
    ]

    print()
    print(condition)

    print(
        subset[
            [
                "metric",
                "pysr_median",
                "mlp_median",
                "median_ratio_pysr_to_mlp",
                "paired_wilcoxon_pvalue",
                "holm_adjusted_pvalue",
                "fraction_pysr_better",
            ]
        ].to_string(
            index=False
        )
    )


print()
print("=" * 90)
print("RECOVERED b PARAMETER — CONDITION C")
print("=" * 90)

print(
    parameter_table[
        [
            "replicate",
            "expression",
            "taxonomy_name",
            "recovered_b",
            "abs_b_error",
        ]
    ].to_string(
        index=False
    )
)

print()
print(
    "Mean recovered b: "
    f"{pysr_c['recovered_b'].mean():.6f}"
)

print(
    "Median recovered b: "
    f"{pysr_c['recovered_b'].median():.6f}"
)

print(
    "Mean absolute |b-1|: "
    f"{pysr_c['abs_b_error'].mean():.6f}"
)

print(
    "Median absolute |b-1|: "
    f"{pysr_c['abs_b_error'].median():.6f}"
)

rec = recovery_statistics.copy()

x = rec[
    "theoretical_dkl"
].to_numpy()

structural_y = rec[
    "structural_family_rate"
].to_numpy()

exact_y = rec[
    "exact_rate"
].to_numpy()

structural_low = rec[
    "structural_family_ci_low"
].to_numpy()

structural_high = rec[
    "structural_family_ci_high"
].to_numpy()

exact_low = rec[
    "exact_rate_ci_low"
].to_numpy()

exact_high = rec[
    "exact_rate_ci_high"
].to_numpy()

structural_low = np.minimum(
    structural_low,
    structural_y,
)

structural_high = np.maximum(
    structural_high,
    structural_y,
)

exact_low = np.minimum(
    exact_low,
    exact_y,
)

exact_high = np.maximum(
    exact_high,
    exact_y,
)

structural_lower_error = np.maximum(
    0.0,
    structural_y - structural_low,
)

structural_upper_error = np.maximum(
    0.0,
    structural_high - structural_y,
)

exact_lower_error = np.maximum(
    0.0,
    exact_y - exact_low,
)

exact_upper_error = np.maximum(
    0.0,
    exact_high - exact_y,
)

plt.figure(
    figsize=(7, 5)
)

plt.errorbar(
    x,
    structural_y,
    yerr=[
        structural_lower_error,
        structural_upper_error,
    ],
    fmt="o",
    capsize=4,
    label="Structural-family recovery",
)

plt.errorbar(
    x,
    exact_y,
    yerr=[
        exact_lower_error,
        exact_upper_error,
    ],
    fmt="s",
    capsize=4,
    label="Exact symbolic recovery",
)

plt.xlabel(
    "Theoretical $D_{KL}$"
)

plt.ylabel(
    "Empirical recovery rate"
)

plt.ylim(
    -0.05,
    1.05,
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "recovery_vs_dkl.png",
    dpi=300,
)

plt.close()

values = []
positions = []
labels = []

position = 1

for condition in CONDITION_ORDER:

    for model in MODEL_ORDER:

        subset = df[
            (
                df["condition"]
                == condition
            )
            &
            (
                df["model"]
                == model
            )
        ]

        values.append(
            subset[
                "interpolation_mse"
            ].to_numpy(
                dtype=float
            )
        )

        positions.append(
            position
        )

        labels.append(
            f"{condition.split()[1]}\n{model}"
        )

        position += 1

    position += 1

plt.figure(
    figsize=(10, 6)
)

plt.boxplot(
    values,
    positions=positions,
    widths=0.65,
)

plt.yscale(
    "log"
)

plt.xticks(
    positions,
    labels,
)

plt.ylabel(
    "Interpolation MSE (log scale)"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "interpolation_mse.png",
    dpi=300,
)

plt.close()

values = []
positions = []
labels = []

position = 1

for condition in CONDITION_ORDER:

    for model in MODEL_ORDER:

        subset = df[
            (
                df["condition"]
                == condition
            )
            &
            (
                df["model"]
                == model
            )
        ]

        values.append(
            subset[
                "extrapolation_mse"
            ].to_numpy(
                dtype=float
            )
        )

        positions.append(
            position
        )

        labels.append(
            f"{condition.split()[1]}\n{model}"
        )

        position += 1

    position += 1

plt.figure(
    figsize=(10, 6)
)

plt.boxplot(
    values,
    positions=positions,
    widths=0.65,
)

plt.yscale(
    "log"
)

plt.xticks(
    positions,
    labels,
)

plt.ylabel(
    "Extrapolation MSE (log scale)"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "extrapolation_mse.png",
    dpi=300,
)

plt.close()

normalized_values = []
positions = []
labels = []

position = 1

for condition in CONDITION_ORDER:

    for model in MODEL_ORDER:

        subset = df[
            (
                df["condition"]
                == condition
            )
            &
            (
                df["model"]
                == model
            )
        ].copy()

        noise_variance = (
            float(
                subset["sigma"].iloc[0]
            )
            ** 2
        )

        normalized_values.append(
            (
                subset[
                    "interpolation_mse"
                ].to_numpy(
                    dtype=float
                )
                / noise_variance
            )
        )

        positions.append(
            position
        )

        labels.append(
            f"{condition.split()[1]}\n{model}"
        )

        position += 1

    position += 1

plt.figure(
    figsize=(10, 6)
)

plt.boxplot(
    normalized_values,
    positions=positions,
    widths=0.65,
)

plt.yscale(
    "log"
)

plt.axhline(
    1.0,
    linestyle="--",
    linewidth=1.0,
)

plt.xticks(
    positions,
    labels,
)

plt.ylabel(
    "Interpolation MSE / noise variance"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "normalized_prediction_error.png",
    dpi=300,
)

plt.close()

parameter_values = (
    pysr_c[
        "recovered_b"
    ]
    .dropna()
    .to_numpy(
        dtype=float
    )
)

replicates = np.arange(
    1,
    len(parameter_values) + 1,
)

plt.figure(
    figsize=(7, 5)
)

plt.plot(
    replicates,
    parameter_values,
    marker="o",
    linestyle="-",
)

plt.axhline(
    1.0,
    linestyle="--",
    linewidth=1.0,
)

plt.xlabel(
    "Replicate"
)

plt.ylabel(
    "Recovered denominator parameter $b$"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "recovered_parameter_b.png",
    dpi=300,
)

plt.close()

print()
print("=" * 90)
print("ANALYSIS COMPLETE")
print("=" * 90)

print()
print("Tables:")
print(
    "  results/condition_summary.csv"
)
print(
    "  results/recovery_statistics.csv"
)
print(
    "  results/model_comparison_statistics.csv"
)
print(
    "  results/bootstrap_statistics.csv"
)
print(
    "  results/recovered_parameters.csv"
)

print()
print("Figures:")
print(
    "  figures/recovery_vs_dkl.png"
)
print(
    "  figures/interpolation_mse.png"
)
print(
    "  figures/extrapolation_mse.png"
)
print(
    "  figures/normalized_prediction_error.png"
)
print(
    "  figures/recovered_parameter_b.png"
)

print()
print(
    "The statistical outputs are ready for scientific interpretation."
)