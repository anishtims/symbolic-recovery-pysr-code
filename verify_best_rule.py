"""
direct check of the claim that applying PySR's documented 'best' rule to the saved hall of fame
gives the same expression as running PySR itself with model_selection="best".

runs PySR (about 2.5 minutes each depending on the device) on three datasets with model_selection="best" and compares the
returned expression, as a function, with the expression our rule produced from the saved tables.
    python verify_best_rule.py
    
what it needs: results/hof_summary_500.csv, results/sweep_summary.csv
"""
import json
import numpy as np
import pandas as pd
from pysr import PySRRegressor

from check_reproduction import same_function
from src.datasets import generate_dataset

with open("config/main_config.json", encoding="utf-8") as fh:
    MAXSIZE = json.load(fh)["maxsize"]

hof = pd.read_csv("results/hof_summary_500.csv")
sweep = pd.read_csv("results/sweep_summary.csv")

CASES = [  # (label, x_max, sigma, replicate, expected 'best' expression from our saved-table rule)
    ("Condition A, replicate 0", 0.5, 0.01, 0,
     hof[(hof.condition.str.startswith("Condition A")) & (hof.replicate == 0)]["best_expr"].iloc[0]),
    ("Condition B, replicate 0", 1.0, 0.02, 0,
     hof[(hof.condition.str.startswith("Condition B")) & (hof.replicate == 0)]["best_expr"].iloc[0]),
    ("Sweep sigma=0.05, replicate 0", 0.5, 0.05, 0,
     sweep[np.isclose(sweep.sigma, 0.05) & (sweep.replicate == 0)]["best_expr"].iloc[0]),
]

ok_all = True
for label, x_max, sigma, rep, expected in CASES:
    X, Y = generate_dataset(100, x_max, sigma, 1000 + rep, 2000 + rep)
    model = PySRRegressor(niterations=500, binary_operators=["+", "-", "*", "/"], unary_operators=[],
                          maxsize=MAXSIZE, model_selection="best", random_state=3000 + rep,
                          deterministic=True, procs=0, temp_equation_file=True, verbosity=0)
    model.fit(X, Y)
    got = str(model.sympy())
    same = same_function(got, expected)
    ok_all &= same
    print(f"{label}: {'PASS' if same else 'DIFFERS'} | PySR best -> {got} | saved-table rule -> {expected}", flush=True)
print("\nALL PASS" if ok_all else "\nAt least one case differs: do NOT state that the two agree; tell me the output.")
