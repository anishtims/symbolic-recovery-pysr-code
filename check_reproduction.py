"""
did diagnose_hof.py reproduce the expressions stored in the paper's results?
diagnose_hof.py compared two STRINGS in different formats:
    PySR table       "x0 * 0.73831135"
    model.sympy()    "0.73831135*x0"

these are the same function but never equal as text, so its'score_pick_matches_stored' column is unreliable. 
this script compares the FUNCTIONS numerically instead (does not rerun PySR).

usage (after, or even while, diagnose_hof.py is running):
    python check_reproduction.py
    python check_reproduction.py --niterations 500
"""

import argparse

import numpy as np
import pandas as pd
import sympy as sp

X0 = sp.Symbol("x0")
GRID = np.linspace(0.01, 5.0, 60)


def as_function(expr_str):
    expr = sp.sympify(str(expr_str), locals={"x0": X0, "x": X0})
    fn = sp.lambdify(X0, expr, modules=["numpy"])
    return lambda g: np.broadcast_to(np.asarray(fn(g), dtype=float), g.shape)


def same_function(a, b, rtol=1e-6):
    try:
        return bool(np.allclose(as_function(a)(GRID), as_function(b)(GRID), rtol=rtol, atol=1e-9))
    except Exception:
        return False


def main(niterations):
    summ = pd.read_csv(f"results/hof_summary_{niterations}.csv")
    final = pd.read_csv("results/final_results.csv")
    final = final[final["model"] == "PySR"][["condition", "replicate", "expression"]]
    d = summ.merge(final, on=["condition", "replicate"], how="left")
    d["reproduced"] = [same_function(s, e) for s, e in zip(d["score_expr"], d["expression"])]

    show = d[["condition", "replicate", "score_expr", "expression", "reproduced"]]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print(show.to_string(index=False))
    print(f"\nReproduced {int(d['reproduced'].sum())} of {len(d)} stored expressions.")
    if not d["reproduced"].all():
        print("Not all reproduced: compare the rows above before trusting the rerun.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--niterations", type=int, default=500)
    main(ap.parse_args().niterations)