"""
Recovery counts under different PySR model-selection rules, computed from the
saved hall of fame. NO new PySR runs are needed.

WHY
---
diagnose_hof.py showed the rational law is in the hall of fame in every A/B run
and that the choice of selection rule decides whether it is returned. This script
produces the table the paper needs, and checks that the result is not an artifact
of PySR's arbitrary 1.5x threshold in the "best" rule.

Rules
-----
  score      highest score                              (what the paper used)
  accuracy   lowest loss
  best_f     highest score among rows with loss <= f x min loss
             f = 1.5 is PySR's documented default; the others are a sensitivity sweep

Usage
-----
    python analyze_selection_rules.py                       # reads results/hof_rows_500.csv
    python analyze_selection_rules.py --niterations 500

Output: results/selection_rule_recovery.csv
"""

import argparse

import pandas as pd

FACTORS = [1.1, 1.25, 1.5, 2.0, 3.0, 5.0]
FAMILY = {"Exact Symbolic", "Structural"}


def pick(group, rule, factor=None):
    if rule == "score":
        return group.loc[group["score"].idxmax()]
    if rule == "accuracy":
        return group.loc[group["loss"].idxmin()]
    ok = group[group["loss"] <= factor * group["loss"].min()]
    return ok.loc[ok["score"].idxmax()]


def main(niterations):
    hof = pd.read_csv(f"results/hof_rows_{niterations}.csv")
    rules = [("score", None), ("accuracy", None)] + [("best", f) for f in FACTORS]

    records = []
    for (cond, rep), g in hof.groupby(["condition", "replicate"]):
        g = g.reset_index(drop=True)
        for rule, f in rules:
            row = pick(g, rule, f)
            records.append({
                "condition": cond, "replicate": rep,
                "rule": rule if f is None else f"best_f{f}",
                "complexity": row["complexity"], "taxonomy": row["taxonomy_name"],
                "in_family": row["taxonomy_name"] in FAMILY,
                "exact": row["taxonomy_name"] == "Exact Symbolic",
            })
    d = pd.DataFrame(records)

    out = (d.groupby(["condition", "rule"])
             .agg(n=("replicate", "count"), structural_family=("in_family", "sum"),
                  exact=("exact", "sum"), median_complexity=("complexity", "median"))
             .reset_index())
    out.to_csv("results/selection_rule_recovery.csv", index=False)

    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("\n(structural_family counts both Structural and Exact Symbolic)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--niterations", type=int, default=500)
    main(ap.parse_args().niterations)