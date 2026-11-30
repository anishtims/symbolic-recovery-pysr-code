"""
diagnose why PySR did not return the rational law in Conditions A and B.
why: main_experiment.py stores only the one expression PySR selected. for any law, a miss can 
come from three different places (search, selection or information), and 
the selected expression alone cannot tell them apart. this script recovers the full hall of fame 
for x/(1+x) in conditions A to C. for the Hill equation and the velocity law, run_law.py saves the 
full hall of fame from the start, and analyze_law.py separates the three causes:

  1. SEARCH -->    the true law x/(x+b) never entered the hall of fame
                   (too few iterations, local minima, ...)
  2. SELECTION --> it WAS in the hall of fame, but the selection rule
                   (model_selection="score") picked a different row
  3. INFORMATION --> the data really cannot separate the candidates
                     (the oracle baselines in oracle_baseline.py and lawfit.py show this is not the case 
                     for any of the three laws in the conditions tested)

how: for every condition x replicate this script re-runs PySR with exactly the same
data and seeds as main_experiment.py, saves the full hall of fame, classifies
every row with the taxonomy, and applies three selection rules to the same table:

  "accuracy"  lowest loss
  "score"     highest score                         <-- what the paper used
  "best"      highest score among rows whose loss <= 1.5 x the lowest loss
              <-- PySR's documented DEFAULT

sanity check: the "score" pick should equal the expression stored in
results/final_results.csv. if it does not, stop and investigate
(version/platform nondeterminism).

usage:
    python diagnose_hof.py                         # 500 iterations (reproduce the paper)
    python diagnose_hof.py --niterations 5000      # does a bigger budget change things?
    python diagnose_hof.py --conditions A B        # subset (matches on name prefix)

outputs (resumable, appended after every run):
    results/hof_rows_<niterations>.csv      one row per hall-of-fame equation
    results/hof_summary_<niterations>.csv   one row per run
"""

import argparse
import json
import os
import time

import pandas as pd

from src.datasets import generate_dataset
from src.equivalence import classify_expression
from src.symbolic_recovery import run_pysr

CONFIG_PATH = "config/main_config.json"
FINAL_PATH = "results/final_results.csv"


def select_row(eq, rule):
    """apply a PySR model-selection rule to a hall-of-fame DataFrame."""
    if rule == "accuracy":
        return eq.loc[eq["loss"].idxmin()]
    if rule == "score":
        return eq.loc[eq["score"].idxmax()]
    if rule == "best":
        ok = eq[eq["loss"] <= 1.5 * eq["loss"].min()]
        return ok.loc[ok["score"].idxmax()]
    raise ValueError(rule)


def expr_of(row):
    """string form used for classification (x0 variable naming)."""
    return str(row["sympy_format"]) if "sympy_format" in row.index else str(row["equation"])


def append(path, df):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def already_done(path, condition, replicate):
    if not os.path.exists(path):
        return False
    d = pd.read_csv(path)
    return ((d["condition"] == condition) & (d["replicate"] == replicate)).any()


def main(niterations, name_filters):
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    maxsize = cfg["maxsize"]
    replicates = cfg["replicates"]

    stored = None
    if os.path.exists(FINAL_PATH):
        s = pd.read_csv(FINAL_PATH)
        stored = s[s["model"] == "PySR"].set_index(["condition", "replicate"])["expression"]

    os.makedirs("results", exist_ok=True)
    rows_path = f"results/hof_rows_{niterations}.csv"
    summ_path = f"results/hof_summary_{niterations}.csv"

    for c in cfg["conditions"]:
        if name_filters and not any(c["name"].startswith(f) or f in c["name"] for f in name_filters):
            continue
        N, x_max, sigma = c["N"], c["x_max"], c["sigma"]

        for rep in range(replicates):
            if already_done(summ_path, c["name"], rep):
                continue

            X, Y = generate_dataset(N, x_max, sigma, 1000 + rep, 2000 + rep)
            t0 = time.time()
            _, eq, model = run_pysr(X, Y, seed=3000 + rep,
                                    config={"niterations": niterations, "maxsize": maxsize})
            eq = eq.reset_index(drop=True).copy()

            codes, names = [], []
            for _, r in eq.iterrows():
                code, nm = classify_expression(expr_of(r), x_max=x_max, sigma=sigma, N=N, X=X, Y=Y)
                codes.append(code)
                names.append(nm)
            eq["taxonomy_class"], eq["taxonomy_name"] = codes, names
            eq["is_rational_family"] = eq["taxonomy_class"].isin([1, 2])

            meta = {"condition": c["name"], "replicate": rep, "niterations": niterations}
            hof = eq[["complexity", "loss", "score", "equation", "taxonomy_class", "taxonomy_name"]].copy()
            for k, v in meta.items():
                hof.insert(0, k, v)
            append(rows_path, hof)

            summary = {**meta, "runtime_s": time.time() - t0, "hof_size": len(eq),
                       "rational_in_hof": bool(eq["is_rational_family"].any()),
                       "min_rational_complexity": (eq.loc[eq["is_rational_family"], "complexity"].min()
                                                   if eq["is_rational_family"].any() else None),
                       "min_loss": eq["loss"].min(), "noise_variance": sigma ** 2}

            for rule in ("score", "best", "accuracy"):
                row = select_row(eq, rule)
                summary[f"{rule}_expr"] = row["equation"]
                summary[f"{rule}_class"] = row["taxonomy_name"]
                summary[f"{rule}_loss"] = row["loss"]
                summary[f"{rule}_complexity"] = row["complexity"]

            if stored is not None and (c["name"], rep) in stored.index:
                summary["score_pick_matches_stored"] = (
                    str(select_row(eq, "score")["equation"]).replace(" ", "")
                    == str(stored[(c["name"], rep)]).replace(" ", ""))
            append(summ_path, pd.DataFrame([summary]))
            print(f"{c['name']} rep={rep}: rational_in_hof={summary['rational_in_hof']} | "
                  f"score->{summary['score_class']} | best->{summary['best_class']} | "
                  f"accuracy->{summary['accuracy_class']}")

    if os.path.exists(summ_path):
        d = pd.read_csv(summ_path)
        print("\nSUMMARY (counts of runs, out of replicates per condition)")
        print(d.groupby("condition").agg(
            rational_in_hof=("rational_in_hof", "sum"),
            score_rational=("score_class", lambda s: s.isin(["Exact Symbolic", "Structural"]).sum()),
            best_rational=("best_class", lambda s: s.isin(["Exact Symbolic", "Structural"]).sum()),
            accuracy_rational=("accuracy_class", lambda s: s.isin(["Exact Symbolic", "Structural"]).sum()),
        ).to_string())
        if "score_pick_matches_stored" in d.columns:
            print("\n'score' pick reproduces stored paper expression:",
                  d["score_pick_matches_stored"].mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--niterations", type=int, default=500)
    ap.add_argument("--conditions", nargs="*", default=None)
    a = ap.parse_args()
    main(a.niterations, a.conditions)