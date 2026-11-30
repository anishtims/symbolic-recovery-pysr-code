"""
noise-aware selection rules applied to the saved hall-of-fame tables.

why: we find that PySR's "score" and "best" rules compare loss ratios without using the noise
level sigma, and that this passes over the law even when the data support it (Mechanism 2). the discussion section
suggests that a rule which uses sigma might close part of the gap. every hall of fame is saved, so such rules
can be tested on the same tables without rerunning the search.

the rules and their thresholds were fixed in this file before the script was first run, and they were not
changed after seeing the results. The analysis is exploratory (post hoc), like bic-hof.

Rules (N = 100 observations, sigma = noise standard deviation of the dataset, loss = training MSE,
k = number of numeric constants in the expression, counted as in sigma_sweep.count_constants):
  nf_known   noise-floor rule, sigma known.
             under a correct model, N * loss / sigma^2 is approximately chi-square, so loss lies near sigma^2
             with a spread of about sigma^2 * sqrt(2/N). the rule returns the simplest entry (lowest complexity)
             whose loss <= sigma^2 * (1 + Z * sqrt(2/N)), Z = 1.645 (one-sided 95%). at N = 100 the
             threshold is about 1.23 sigma^2. if no entry qualifies, it returns the lowest-loss entry.
  bic_known  BIC with sigma known: argmin  N * loss / sigma^2 + k * ln N.
             (bic-hof in the paper uses N * ln(loss), which estimates sigma from the data.)
  nf_est     noise-floor rule with sigma estimated from the table itself:
             sigma_hat^2 = L_min * N / (N - k_min), where L_min is the lowest loss in the table and k_min the
             number of constants of that entry. then the nf_known rule with sigma_hat.

for reference the script also applies the rules already in the paper: score, best (tau = 1.5) and bic-hof
(argmin N * ln(loss) + k * ln N), and reports the ceiling "law in hall of fame".

sensitivity: nf_known and bic_known are repeated with sigma misspecified by a factor 0.8 and 1.2.

inputs (results/):
  hof_rows_500.csv                    x/(1+x), Conditions A-C (taxonomy column already stored)
  sweep_hof_rows.csv                  x/(1+x), noise sweep at X_max = 0.5 (taxonomy column already stored)
  hill2_main_hof.csv                  Hill equation (classified here with laws.classify)
  velocity_main_cond-{A,B,C}_hof.csv  velocity law (classified here with laws.classify)

outputs (results/):
  noise_aware_selection_perrun.csv    one row per run: what every rule picks (complexity and class)
  noise_aware_selection_summary.csv   counts per set and condition
  noise_aware_selection.txt           the printed report

usage (from the repository root):
  python noise_aware_selection.py
"""
import io
import os
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from laws import LAWS, classify
from sigma_sweep import count_constants

R = "results/"
N = 100
Z = 1.645
NF_FACTOR = 1.0 + Z * np.sqrt(2.0 / N)
SENSITIVITY = (0.8, 1.2)
FAMILY = {"Exact Symbolic", "Structural"}

MAIN_SIGMA = {"A": 0.01, "B": 0.02, "C": 0.05}
MAIN_XMAX = {"A": 0.5, "B": 1.0, "C": 2.0}


# rules: each takes one hall-of-fame table (sorted by complexity) and returns the chosen row
def rule_score(t, sigma):
    return t.loc[t["score"].idxmax()]


def rule_best(t, sigma, tau=1.5):
    ok = t[t["loss"] <= tau * t["loss"].min()]
    return ok.loc[ok["score"].idxmax()]


def rule_bic_hof(t, sigma):
    return t.loc[(N * np.log(t["loss"]) + t["k"] * np.log(N)).idxmin()]


def rule_nf(t, sigma):
    ok = t[t["loss"] <= sigma**2 * NF_FACTOR]
    if len(ok) == 0:
        return t.loc[t["loss"].idxmin()]
    return ok.loc[ok["complexity"].idxmin()]


def rule_bic_known(t, sigma):
    return t.loc[(N * t["loss"] / sigma**2 + t["k"] * np.log(N)).idxmin()]


def sigma_hat(t):
    r = t.loc[t["loss"].idxmin()]
    return float(np.sqrt(r["loss"] * N / (N - r["k"])))


RULES = {
    "score": lambda t, s: rule_score(t, s),
    "best": lambda t, s: rule_best(t, s),
    "bic_hof": lambda t, s: rule_bic_hof(t, s),
    "nf_known": lambda t, s: rule_nf(t, s),
    "bic_known": lambda t, s: rule_bic_known(t, s),
    "nf_est": lambda t, s: rule_nf(t, sigma_hat(t)),
}
for f_ in SENSITIVITY:
    RULES[f"nf_known_x{f_}"] = (lambda f: (lambda t, s: rule_nf(t, f * s)))(f_)
    RULES[f"bic_known_x{f_}"] = (lambda f: (lambda t, s: rule_bic_known(t, f * s)))(f_)


def load_tables():
    """Yield (set, condition, sigma, replicate, table) with columns complexity, loss, score, k, cls."""
    m = pd.read_csv(R + "hof_rows_500.csv")
    m["c"] = m["condition"].str.extract(r"Condition (\w)")[0]
    for (c, rep), t in m.groupby(["c", "replicate"]):
        yield "x/(1+x) main", c, MAIN_SIGMA[c], rep, t.assign(cls=t["taxonomy_name"])

    s = pd.read_csv(R + "sweep_hof_rows.csv")
    for (sig, rep), t in s.groupby(["sigma", "replicate"]):
        yield "x/(1+x) sweep", f"sigma={sig:g}", float(sig), rep, t.assign(cls=t["taxonomy_name"])

    cache = {}
    for law, files in [("hill2", ["hill2_main_hof.csv"]),
                       ("velocity", [f"velocity_main_cond-{c}_hof.csv" for c in "ABC"])]:
        d = pd.concat([pd.read_csv(R + f) for f in files], ignore_index=True)
        for (c, rep), t in d.groupby(["condition", "replicate"]):
            xm, sig = float(t["x_max"].iloc[0]), float(t["sigma"].iloc[0])
            cls = []
            for e in t["expr"]:
                key = (law, e, xm, sig)
                if key not in cache:
                    cache[key] = classify(LAWS[law], e, xm, sig)
                cls.append(cache[key])
            yield law, c, sig, rep, t.assign(cls=cls)


def main():
    rows = []
    for set_, cond, sig, rep, t in load_tables():
        t = t.sort_values("complexity").reset_index(drop=True)
        t["k"] = t["equation"].map(count_constants)
        r = {"set": set_, "condition": cond, "sigma": sig, "replicate": rep,
             "law_in_hof": bool(t["cls"].isin(FAMILY).any()),
             "law_complexity": int(t.loc[t["cls"].isin(FAMILY), "complexity"].min()) if t["cls"].isin(FAMILY).any() else -1,
             "sigma_hat_over_sigma": sigma_hat(t) / sig}
        for name, rule in RULES.items():
            p = rule(t, sig)
            r[f"{name}_complexity"] = int(p["complexity"])
            r[f"{name}_class"] = p["cls"]
            r[f"{name}_law"] = p["cls"] in FAMILY
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(R + "noise_aware_selection_perrun.csv", index=False)

    main_rules = ["score", "best", "bic_hof", "nf_known", "bic_known", "nf_est"]
    sens_rules = [k for k in RULES if "_x" in k]
    order = {"x/(1+x) main": 0, "x/(1+x) sweep": 1, "hill2": 2, "velocity": 3}
    summ = (per.assign(o=per["set"].map(order))
            .groupby(["o", "set", "condition"], sort=True)
            .agg(runs=("replicate", "size"), law_in_hof=("law_in_hof", "sum"),
                 **{r: (f"{r}_law", "sum") for r in main_rules + sens_rules})
            .reset_index().drop(columns="o"))
    summ.to_csv(R + "noise_aware_selection_summary.csv", index=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Noise-aware selection rules on the saved hall-of-fame tables (exploratory, rules fixed in advance)")
        print(f"N = {N}, Z = {Z}, noise-floor threshold = {NF_FACTOR:.3f} sigma^2\n")
        print("Runs whose selected expression is in the law family (law in hall of fame = ceiling for any rule):\n")
        print(summ[["set", "condition", "runs", "law_in_hof"] + main_rules].to_string(index=False))
        print("\nTotals:")
        tot = summ.groupby("set", sort=False)[["runs", "law_in_hof"] + main_rules].sum()
        print(tot.to_string())

        print("\nSensitivity to a misspecified sigma (factor applied to the true sigma):\n")
        print(summ[["set", "condition", "law_in_hof", "nf_known", "bic_known"] + sens_rules].to_string(index=False))

        pres = per[per["law_in_hof"]]
        print("\nRuns where the law IS in the hall of fame: recovered by each rule / runs")
        for s_, g in pres.groupby("set", sort=False):
            print(f"  {s_:15s} " + "  ".join(f"{r} {int(g[f'{r}_law'].sum())}/{len(g)}" for r in main_rules))

        print("\nWhen a rule misses although the law is present, the complexity it picks instead (law complexity in brackets):")
        for r in ["nf_known", "bic_known", "nf_est"]:
            miss = pres[~pres[f"{r}_law"]]
            if len(miss):
                txt = ", ".join(f"{a.set}/{a.condition}/rep{a.replicate}: {getattr(a, r + '_complexity')} "
                                f"[{a.law_complexity}] {getattr(a, r + '_class')}" for a in miss.itertuples())
                print(f"  {r}: {txt}")
            else:
                print(f"  {r}: no misses")

        absn = per[~per["law_in_hof"]]
        print(f"\nRuns WITHOUT the law in the hall of fame ({len(absn)}): class of what each rule returns")
        for r in main_rules:
            print(f"  {r:10s} " + ", ".join(f"{k} {v}" for k, v in absn[f"{r}_class"].value_counts().items()))

        print("\nsigma_hat / sigma (nf_est): median {:.3f}, range {:.3f} to {:.3f}".format(
            per["sigma_hat_over_sigma"].median(), per["sigma_hat_over_sigma"].min(), per["sigma_hat_over_sigma"].max()))
    text = buf.getvalue()
    print(text)
    with open(R + "noise_aware_selection.txt", "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()