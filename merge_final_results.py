"""
to create the authoritative final results dataset.

sources:
1. results/main_results.csv
   --> keep ONLY the 30 PySR rows

2. results/mlp_results_v2.csv
   --> use all 30 clean MLP rows

output: results/final_results.csv
"""

from pathlib import Path

import pandas as pd


MAIN_PATH = Path(
    "results/main_results.csv"
)

MLP_PATH = Path(
    "results/mlp_results_v2.csv"
)

FINAL_PATH = Path(
    "results/final_results.csv"
)


KEY_COLUMNS = [
    "condition",
    "replicate",
    "N",
    "x_max",
    "sigma",
    "dataset_seed_x",
    "dataset_seed_noise",
]


def main():

    print()
    print("=" * 80)
    print("CREATING FINAL RESULTS")
    print("=" * 80)

    main_df = pd.read_csv(
        MAIN_PATH
    )

    mlp_df = pd.read_csv(
        MLP_PATH
    )

    print(
        f"main_results.csv rows : {len(main_df)}"
    )

    print(
        f"mlp_results_v2.csv rows: {len(mlp_df)}"
    )

    pysr_df = main_df[
        main_df["model"] == "PySR"
    ].copy()

    if len(pysr_df) != 30:
        raise RuntimeError(
            "Expected exactly 30 PySR rows "
            f"in main_results.csv, found {len(pysr_df)}."
        )

    if pysr_df.duplicated(
        subset=["condition", "replicate"]
    ).any():

        raise RuntimeError(
            "Duplicate PySR condition/replicate "
            "pairs detected."
        )

    if len(mlp_df) != 30:
        raise RuntimeError(
            "Expected exactly 30 MLP rows "
            f"in mlp_results_v2.csv, found {len(mlp_df)}."
        )

    if not (
        mlp_df["model"] == "MLP"
    ).all():

        raise RuntimeError(
            "mlp_results_v2.csv contains "
            "non-MLP rows."
        )

    if mlp_df.duplicated(
        subset=["condition", "replicate"]
    ).any():

        raise RuntimeError(
            "Duplicate MLP condition/replicate "
            "pairs detected."
        )

    if not (
        mlp_df["converged"] == True
    ).all():

        raise RuntimeError(
            "Not all MLP fits are marked converged."
        )

    if (
        mlp_df["warning"]
        .fillna("")
        .astype(str)
        .str.strip()
        != ""
    ).any():

        raise RuntimeError(
            "Convergence warnings remain in "
            "mlp_results_v2.csv."
        )

    if (
        mlp_df["error"]
        .fillna("")
        .astype(str)
        .str.strip()
        != ""
    ).any():

        raise RuntimeError(
            "Run errors remain in "
            "mlp_results_v2.csv."
        )

    pysr_keys = (
        pysr_df[KEY_COLUMNS]
        .sort_values(
            ["condition", "replicate"]
        )
        .reset_index(drop=True)
    )

    mlp_keys = (
        mlp_df[KEY_COLUMNS]
        .sort_values(
            ["condition", "replicate"]
        )
        .reset_index(drop=True)
    )

    if not pysr_keys.equals(
        mlp_keys
    ):

        print()
        print("PySR dataset keys:")
        print(pysr_keys.to_string(index=False))

        print()
        print("MLP dataset keys:")
        print(mlp_keys.to_string(index=False))

        raise RuntimeError(
            "PySR and MLP rows do not correspond "
            "to identical datasets."
        )

    print(
        "Dataset consistency : PASS"
    )

    final_df = pd.concat(
        [
            pysr_df,
            mlp_df,
        ],
        ignore_index=True,
        sort=False,
    )

    if len(final_df) != 60:
        raise RuntimeError(
            "Expected 60 final rows, "
            f"found {len(final_df)}."
        )

    model_counts = (
        final_df["model"]
        .value_counts()
        .to_dict()
    )

    if model_counts.get(
        "PySR",
        0
    ) != 30:

        raise RuntimeError(
            "Final dataset does not contain "
            "30 PySR rows."
        )

    if model_counts.get(
        "MLP",
        0
    ) != 30:

        raise RuntimeError(
            "Final dataset does not contain "
            "30 MLP rows."
        )

    if final_df.duplicated(
        subset=[
            "condition",
            "replicate",
            "model",
        ]
    ).any():

        raise RuntimeError(
            "Duplicate model/condition/replicate "
            "rows detected in final dataset."
        )

    condition_order = [
        "Condition A (Info-Limited)",
        "Condition B (Transition)",
        "Condition C (Info-Rich)",
    ]

    final_df["_condition_order"] = (
        final_df["condition"]
        .map(
            {
                name: i
                for i, name in enumerate(
                    condition_order
                )
            }
        )
    )

    final_df = (
        final_df
        .sort_values(
            [
                "_condition_order",
                "replicate",
                "model",
            ]
        )
        .drop(
            columns=["_condition_order"]
        )
        .reset_index(
            drop=True
        )
    )

    FINAL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_df.to_csv(
        FINAL_PATH,
        index=False,
    )

    print()
    print("=" * 80)
    print("FINAL RESULTS CREATED")
    print("=" * 80)

    print(
        f"Output : {FINAL_PATH}"
    )

    print(
        f"Rows   : {len(final_df)}"
    )

    print(
        f"Models : {model_counts}"
    )

    print()
    print("Rows by condition/model:")

    print(
        final_df
        .groupby(
            ["condition", "model"]
        )
        .size()
        .to_string()
    )

    print()
    print(
        "Final results are validated and ready "
        "for statistical analysis."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()