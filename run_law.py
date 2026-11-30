"""
run the paper's protocol on another law and SAVE THE FULL HALL OF FAME of every run.
    python run_law.py --law hill2 --stage pilot            # 1 dataset per condition, about 8 minutes
    python run_law.py --law hill2 --stage main             # 3 conditions x 10 datasets, about 75 minutes
    python run_law.py --law hill2 --stage sweep            # 5 noise levels x 20 datasets, about 4 hours
    python run_law.py --law velocity --stage main
    python run_law.py --law hill2 --stage main --mock      # dry run with a stand-in for PySR (seconds)

Protocol (identical to the paper): N = 100, X ~ Uniform(0, x_max), gaussian noise; dataset i uses seeds
(1000 + i, 2000 + i), PySR seed 3000 + i; operators {+, -, *, /}, no unary operators, maxsize 15,
500 iterations, deterministic=True, procs=0, model_selection="score" (the selection rule is applied
afterwards by analyze_law.py to the saved table, so the stored table does not depend on it).

the run is resumable: it appends to results/<law>_<stage>_hof.csv after every dataset and skips datasets
already present; can run two laws in two terminals at the same time if the machine has two free cores.

outputs:
    results/<law>_<stage>_hof.csv    one row per hall-of-fame entry
    results/<law>_<stage>_runs.csv   one row per run (runtime)
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from laws import LAWS, sigma_at_reference
from lawfit import generate, mock_hof

N = 100
MAXSIZE = 15


def conditions_for(law, stage, sigmas=None):
    if stage in ("pilot", "main"):
        return [(name, xm, s) for name, xm, s in law.conditions]
    if sigmas is None:
        s_star = sigma_at_reference(law, law.sweep_xmax, N)
        sigmas = [float(f"{s_star * m:.2g}") for m in (0.4, 1.0, 2.0, 4.0, 8.0)]
    return [(f"sigma={s}", law.sweep_xmax, s) for s in sigmas]


def run_pysr(X, Y, seed, niterations):
    from pysr import PySRRegressor  # imported here so that --mock works without Julia

    model = PySRRegressor(
        niterations=niterations, binary_operators=["+", "-", "*", "/"], unary_operators=[], maxsize=MAXSIZE,
        model_selection="score", random_state=seed, deterministic=True, procs=0, temp_equation_file=True,
        verbosity=0)
    model.fit(X, Y)
    return model.equations_.reset_index(drop=True).copy()


def done(path, condition, rep):
    if not os.path.exists(path):
        return False
    d = pd.read_csv(path, usecols=["condition", "replicate"])
    return ((d.condition == condition) & (d.replicate == rep)).any()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--law", required=True, choices=[k for k in LAWS if k != "mm"])
    ap.add_argument("--stage", required=True, choices=["pilot", "main", "sweep"])
    ap.add_argument("--niterations", type=int, default=500)
    ap.add_argument("--reps", type=int, default=None, help="datasets per condition (default 1 pilot, 10 main, 20 sweep)")
    ap.add_argument("--sigmas", type=float, nargs="*", default=None, help="sweep noise levels (default: automatic)")
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="run only these conditions (e.g. A); each gets its own output file so that several windows can run in parallel")
    ap.add_argument("--mock", action="store_true", help="use a stand-in for PySR (dry run, NOT real results)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    law = LAWS[a.law]
    reps = a.reps or {"pilot": 1, "main": 10, "sweep": 20}[a.stage]
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.law}_{a.stage}" + ("_MOCK" if a.mock else "")
    conds = conditions_for(law, a.stage, a.sigmas)
    if a.conditions:
        conds = [c for c in conds if c[0] in a.conditions]
        tag += "_cond-" + "".join(a.conditions)
    hof_path, run_path = f"{a.out}/{tag}_hof.csv", f"{a.out}/{tag}_runs.csv"
    print(f"law {a.law}: f = {law.label}; stage {a.stage}; {len(conds)} conditions x {reps} datasets; "
          f"niterations {a.niterations}{'  [MOCK: not real PySR]' if a.mock else ''}")

    for name, xm, s in conds:
        for rep in range(reps):
            if done(hof_path, name, rep):
                continue
            X, Y = generate(law, N, xm, s, 1000 + rep, 2000 + rep)
            t0 = time.time()
            eq = mock_hof(law, X.ravel(), Y) if a.mock else run_pysr(X, Y, 3000 + rep, a.niterations)
            runtime = time.time() - t0
            expr = eq["sympy_format"].astype(str) if "sympy_format" in eq.columns else eq["equation"].astype(str)
            rows = pd.DataFrame({
                "law": a.law, "stage": a.stage, "condition": name, "x_max": xm, "sigma": s, "N": N, "replicate": rep,
                "niterations": a.niterations, "complexity": eq["complexity"].values, "loss": eq["loss"].values,
                "score": eq["score"].values, "equation": eq["equation"].astype(str).values, "expr": expr.values})
            rows.to_csv(hof_path, mode="a", header=not os.path.exists(hof_path), index=False)
            pd.DataFrame([{"law": a.law, "stage": a.stage, "condition": name, "replicate": rep,
                           "runtime_s": runtime, "hof_size": len(eq)}]).to_csv(
                run_path, mode="a", header=not os.path.exists(run_path), index=False)
            print(f"{name} rep {rep}: {len(eq)} rows, {runtime:.0f}s", flush=True)
    print(f"\nDone. Hall-of-fame rows in {hof_path}. Next: python analyze_law.py --law {a.law} --stage {a.stage}"
          + (" --mock" if a.mock else "")
          + ("  (after all condition windows have finished; the analysis merges their files)" if a.conditions else ""))


if __name__ == "__main__":
    main()