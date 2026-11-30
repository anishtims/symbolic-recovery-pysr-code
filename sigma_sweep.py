"""
what is Sigma-sweep: does an INFORMATION limit ever show up, once the selection rule is fixed?

why:
diagnose_hof.py showed that in Conditions A-C the true law was always in PySR's
hall of fame and that the selection rule decided what was returned. that leaves
the paper's ORIGINAL question open: is there a noise level at which the data
genuinely cannot support the true law? conditions A-C cannot answer it, because
X_max and sigma change together and every condition is easy for the oracle.

this script changes one thing: sigma, at a fixed X_max. for every sigma level and
every replicate it
  1. generates the dataset (same seed scheme as the main experiment),
  2. fits the four-model oracle (line, quadratic, x/(x+b), Ax/(Bx+1)) -> BIC/AIC pick,
  3. runs PySR (same settings, 500 iterations), saves the full hall of fame, and
  4. records what the "score", "best" (pysr default) and "accuracy" rules pick.
so PySR and the oracle are compared on the very same datasets.

3 modes:
  python sigma_sweep.py                  # run the sweep (resumable, ~4 h for 100 runs)
  python sigma_sweep.py --oracle-only    # cheap oracle curve over a finer sigma grid (~5 min)
  python sigma_sweep.py --summarize      # table + figure from the saved files
  python sigma_sweep.py --rules          # re-score the saved hall of fame with other selection rules (no PySR)

useful options
  --x-max 0.5   --sigmas 0.02 0.05 0.1 0.2 0.4   --reps 20   --niterations 500
  --reps 15 cuts the run time by 25 percent.

search-budget check (only if PySR(best) and the oracle disagree at some sigma)
  python sigma_sweep.py --sigmas 0.05 --niterations 5000 --failed-only --max-runs 4
  reruns only the replicates where PySR(best) missed the rational family in the
  500-iteration sweep, at 5000 iterations (~25 min each). Results go to separate
  files (results/sweep_summary_5000.csv ...), so the 500-iteration data stay untouched.
  --rep-ids 3 5 7 picks replicates by hand instead.

outputs:
  results/sweep_summary.csv      one row per PySR run (+ oracle on the same data)
  results/sweep_hof_rows.csv     the full hall of fame of every run
  results/sweep_oracle_curve.csv oracle-only curve (fine sigma grid, many datasets)
  results/sweep_recovery.png     the figure for the paper
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.integrate import quad

from src.datasets import generate_dataset
from oracle_baseline import analyse, is_rational

CONFIG_PATH = "config/main_config.json"
BASE_SUMMARY = "results/sweep_summary.csv"      # the 500-iteration sweep
SUMMARY = BASE_SUMMARY
HOF_ROWS = "results/sweep_hof_rows.csv"
ORACLE_CURVE = "results/sweep_oracle_curve.csv"
FIGURE = "results/sweep_recovery.png"
TABLE = "results/sweep_table.csv"

DEFAULT_SIGMAS = [0.02, 0.05, 0.1, 0.2, 0.4]
ORACLE_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
FAMILY = {"Exact Symbolic", "Structural"}


# helpers
def set_paths(niterations):
    """500 iterations keeps the original file names; other budgets get a suffix."""
    global SUMMARY, HOF_ROWS, FIGURE, TABLE
    suf = "" if niterations == 500 else f"_{niterations}"
    SUMMARY = f"results/sweep_summary{suf}.csv"
    HOF_ROWS = f"results/sweep_hof_rows{suf}.csv"
    FIGURE = f"results/sweep_recovery{suf}.png"
    TABLE = f"results/sweep_table{suf}.csv"


def failed_reps(sigma, x_max):
    """replicates where PySR('best') missed the rational family in the 500-iteration sweep."""
    d = pd.read_csv(BASE_SUMMARY)
    d = d[np.isclose(d["sigma"], sigma) & np.isclose(d["x_max"], x_max)]
    return sorted(int(r) for r in d.loc[~d["best_class"].isin(FAMILY), "replicate"])


def dkl_quadratic(x_max, sigma, n=100):
    """expected D_KL(f, best zero-intercept quadratic): eq. (4) and Appendix B of the paper."""
    f = lambda x: x / (1.0 + x)
    X = x_max
    M = np.array([[X**3 / 3, X**4 / 4], [X**4 / 4, X**5 / 5]])
    b = np.array([X**2 / 2 - X + np.log1p(X), X**3 / 3 - X**2 / 2 + X - np.log1p(X)])
    a = np.linalg.solve(M, b)
    ise, _ = quad(lambda x: (f(x) - a[0] * x - a[1] * x * x) ** 2, 0, X)
    return n / (2 * sigma**2) * ise / X


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def append(path, df):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def already_done(sigma, rep, x_max, niterations):
    if not os.path.exists(SUMMARY):
        return False
    d = pd.read_csv(SUMMARY)
    return bool(((np.isclose(d["sigma"], sigma)) & (np.isclose(d["x_max"], x_max))
                 & (d["replicate"] == rep) & (d["niterations"] == niterations)).any())


# mode 1: sweep
def run_sweep(x_max, sigmas, reps, niterations, n, rep_ids=None, failed_only=False, max_runs=None):
    # imported here so --oracle-only and --summarize work without Julia/PySR
    from diagnose_hof import select_row, expr_of
    from src.equivalence import classify_expression
    from src.symbolic_recovery import run_pysr

    with open(CONFIG_PATH, encoding="utf-8") as fh:
        maxsize = json.load(fh)["maxsize"]
    os.makedirs("results", exist_ok=True)
    plan = {}
    for sigma in sigmas:
        if rep_ids:
            ids = list(rep_ids)
        elif failed_only:
            ids = failed_reps(sigma, x_max)
        else:
            ids = list(range(reps))
        plan[sigma] = ids[:max_runs] if max_runs else ids
    total = sum(len(v) for v in plan.values())
    print("Plan:", {k: v for k, v in plan.items()}, flush=True)
    done = 0

    for sigma in sigmas:
        for rep in plan[sigma]:
            done += 1
            if already_done(sigma, rep, x_max, niterations):
                continue
            X, Y = generate_dataset(n, x_max, sigma, 1000 + rep, 2000 + rep)
            orc = analyse(X.ravel(), Y)

            t0 = time.time()
            _, eq, _ = run_pysr(X, Y, seed=3000 + rep,
                                config={"niterations": niterations, "maxsize": maxsize})
            eq = eq.reset_index(drop=True).copy()
            codes, names = [], []
            for _, r in eq.iterrows():
                code, nm = classify_expression(expr_of(r), x_max=x_max, sigma=sigma, N=n, X=X, Y=Y)
                codes.append(code)
                names.append(nm)
            eq["taxonomy_class"], eq["taxonomy_name"] = codes, names
            eq["in_family"] = eq["taxonomy_name"].isin(FAMILY)

            meta = {"x_max": x_max, "sigma": sigma, "replicate": rep}
            hof = eq[["complexity", "loss", "score", "equation",
                      "taxonomy_class", "taxonomy_name"]].copy()
            for k, v in reversed(list(meta.items())):
                hof.insert(0, k, v)
            append(HOF_ROWS, hof)

            summ = {**meta, "niterations": niterations, "runtime_s": time.time() - t0,
                    "dkl_quadratic": dkl_quadratic(x_max, sigma, n),
                    "rational_in_hof": bool(eq["in_family"].any()),
                    "min_loss": eq["loss"].min(), "noise_variance": sigma**2,
                    "oracle_bic": orc["bic_pick"], "oracle_aic": orc["aic_pick"],
                    "oracle_b_hat": orc["b_hat"], "oracle_exact": orc["exact_1pct"]}
            for rule in ("score", "best", "accuracy"):
                row = select_row(eq, rule)
                summ[f"{rule}_expr"] = row["equation"]
                summ[f"{rule}_class"] = row["taxonomy_name"]
                summ[f"{rule}_complexity"] = row["complexity"]
            append(SUMMARY, pd.DataFrame([summ]))
            print(f"[{done}/{total}] sigma={sigma} rep={rep} | in_hof={summ['rational_in_hof']} | "
                  f"score->{summ['score_class']} | best->{summ['best_class']} | "
                  f"oracle(BIC)->{summ['oracle_bic']} | {summ['runtime_s']:.0f}s", flush=True)
    summarize(x_max)


# mode 2: oracle only
def oracle_curve(x_max, grid, mc, n):
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(2027)
    rows = []
    for sigma in grid:
        recs = []
        for _ in range(mc):
            sx, sn = rng.integers(10**6, 10**9, size=2)
            X, Y = generate_dataset(n, x_max, sigma, int(sx), int(sn))
            recs.append(analyse(X.ravel(), Y))
        d = pd.DataFrame(recs)
        rows.append({"x_max": x_max, "sigma": sigma, "n_datasets": mc,
                     "dkl_quadratic": dkl_quadratic(x_max, sigma, n),
                     "P_rational_BIC": d["bic_pick"].map(is_rational).mean(),
                     "P_rational_AIC": d["aic_pick"].map(is_rational).mean(),
                     "P_linear_BIC": (d["bic_pick"] == "linear").mean(),
                     "b_hat_sd": d["b_hat"].std(),
                     "P_exact_within_1pct": d["exact_1pct"].mean()})
        print(f"sigma={sigma}: P(rational | BIC)={rows[-1]['P_rational_BIC']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ORACLE_CURVE, index=False)
    print(out.to_string(index=False))


# mode 3: summary + figure
def summarize(x_max):
    if not os.path.exists(SUMMARY):
        print("No sweep_summary.csv yet.")
        return
    d = pd.read_csv(SUMMARY)
    d = d[np.isclose(d["x_max"], x_max)]
    fam = lambda col: d[col].isin(FAMILY)
    d = d.assign(score_ok=fam("score_class"), best_ok=fam("best_class"),
                 acc_ok=fam("accuracy_class"),
                 best_exact=d["best_class"] == "Exact Symbolic",
                 oracle_ok=d["oracle_bic"].map(is_rational))
    g = d.groupby("sigma").agg(
        n=("replicate", "count"), dkl_quadratic=("dkl_quadratic", "first"),
        in_hof=("rational_in_hof", "sum"), score=("score_ok", "sum"), best=("best_ok", "sum"),
        accuracy=("acc_ok", "sum"), best_exact=("best_exact", "sum"),
        oracle_bic=("oracle_ok", "sum"), b_hat_sd=("oracle_b_hat", "std")).reset_index()
    pd.set_option("display.width", 200)
    print(f"\nSIGMA SWEEP at X_max={x_max}: counts of runs whose pick is in the rational family")
    print(g.to_string(index=False))

    # does PySR(best) agree with the oracle run by run?
    agree = (d["best_ok"] == d["oracle_ok"]).groupby(d["sigma"]).mean()
    print("\nFraction of runs where PySR('best') and oracle(BIC) agree on rational vs not:")
    print(agree.round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    sig = g["sigma"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    series = [("PySR, score rule", "score", "tab:red", "s", 0.93),
              ("PySR, best rule (default)", "best", "tab:blue", "o", 0.98),
              ("Rational form present in PySR's hall of fame", "in_hof", "0.45", "D", 1.03),
              ("Oracle (BIC), same datasets", "oracle_bic", "tab:green", "^", 1.08)]
    for label, col, colour, mk, off in series:
        p = (g[col] / g["n"]).to_numpy()
        ci = np.array([wilcox for wilcox in (wilson(k, m) for k, m in zip(g[col], g["n"]))])
        lo = np.clip(p - ci[:, 0], 0, None)   # clip: float round-off can give -1e-17
        hi = np.clip(ci[:, 1] - p, 0, None)
        ax.errorbar(sig * off, p, yerr=[lo, hi], fmt=mk + "-", color=colour, capsize=3,
                    ms=6, lw=1.4, label=label)
    if os.path.exists(ORACLE_CURVE):
        oc = pd.read_csv(ORACLE_CURVE)
        oc = oc[np.isclose(oc["x_max"], x_max)]
        ax.plot(oc["sigma"], oc["P_rational_BIC"], ":", color="tab:green", lw=1.2,
                label="Oracle (BIC), Monte Carlo")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sig))
    ax.xaxis.set_major_formatter(FixedFormatter([("%g" % v) for v in sig]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel(r"noise level $\sigma$ (log scale), $X_{\max}=%g$, $N=100$" % x_max)
    ax.set_ylabel("fraction of runs (95% Wilson interval)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200, bbox_inches="tight")
    g.to_csv(TABLE, index=False)
    print(f"\nSaved {FIGURE} and {TABLE}")


# mode 4: other selection rules on the saved hall of fame
def count_constants(eq):
    """Number of numeric literals in an expression string (x0 removed first)."""
    return len(re.findall(r"\d+\.?\d*(?:[eE][-+]?\d+)?", re.sub(r"x0", "", str(eq))))


def rules_table(x_max, n, factors=(1.1, 1.25, 1.5, 2.0, 3.0)):
    """apply more selection rules to results/sweep_hof_rows.csv.

    bic_hof is an EXPLORATORY rule (chosen after seeing the sweep): the minimum of
    n*ln(loss) + k*ln(n) over the hall of fame, k = number of numeric constants.
    """
    h = pd.read_csv(HOF_ROWS)
    h = h[np.isclose(h["x_max"], x_max)]
    h = h.assign(k=h["equation"].map(count_constants),
                 fam=h["taxonomy_name"].isin(FAMILY))
    h["bic"] = n * np.log(h["loss"]) + h["k"] * np.log(n)

    def pick(g, rule, f=None):
        if rule == "score":
            return g.loc[g["score"].idxmax()]
        if rule == "accuracy":
            return g.loc[g["loss"].idxmin()]
        if rule == "bic_hof":
            return g.loc[g["bic"].idxmin()]
        ok = g[g["loss"] <= f * g["loss"].min()]
        return ok.loc[ok["score"].idxmax()]

    rules = [("score", None), ("accuracy", None)] + [("best", f) for f in factors] + [("bic_hof", None)]
    recs, c5 = [], []
    for (sigma, rep), g in h.groupby(["sigma", "replicate"]):
        g = g.reset_index(drop=True)
        rec = {"sigma": sigma, "replicate": rep, "in_hof": bool(g["fam"].any())}
        for rule, f in rules:
            rec["best_f%g" % f if rule == "best" else rule] = bool(pick(g, rule, f)["fam"])
        recs.append(rec)
        row5 = g[g["complexity"] == 5]
        c5.append({"sigma": sigma, "replicate": rep,
                   "c5_class": row5["taxonomy_name"].iloc[0] if len(row5) else "(no row)",
                   "in_hof": rec["in_hof"]})
    d, c = pd.DataFrame(recs), pd.DataFrame(c5)
    cols = [col for col in d.columns if col not in ("sigma", "replicate")]
    out = d.groupby("sigma")[cols].sum().astype(int)
    out.insert(0, "n", d.groupby("sigma").size())
    pd.set_option("display.width", 220)
    print("\nRuns (per sigma) whose selected equation is in the rational family, by rule:")
    print(out.to_string())
    print("\nWhat sits in the complexity-5 slot of the hall of fame (PySR keeps ONE equation per complexity):")
    print(pd.crosstab(c["sigma"], c["c5_class"]).to_string())
    absent = c[~c["in_hof"]]
    print("\nRuns with NO rational equation anywhere in the hall of fame, by what holds complexity 5:")
    print(pd.crosstab(absent["sigma"], absent["c5_class"]).to_string() if len(absent) else "  none")
    out.to_csv("results/sweep_rules.csv")
    print("\nSaved results/sweep_rules.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--x-max", type=float, default=0.5)
    ap.add_argument("--sigmas", type=float, nargs="*", default=DEFAULT_SIGMAS)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--niterations", type=int, default=500)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--oracle-only", action="store_true")
    ap.add_argument("--mc", type=int, default=300, help="datasets per sigma in --oracle-only")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--rep-ids", type=int, nargs="*", default=None)
    ap.add_argument("--failed-only", action="store_true")
    ap.add_argument("--max-runs", type=int, default=None, help="cap runs per sigma")
    a = ap.parse_args()
    set_paths(a.niterations)
    if a.oracle_only:
        oracle_curve(a.x_max, ORACLE_GRID, a.mc, a.n)
    elif a.summarize:
        summarize(a.x_max)
    elif a.rules:
        rules_table(a.x_max, a.n)
    else:
        run_sweep(a.x_max, a.sigmas, a.reps, a.niterations, a.n,
                  rep_ids=a.rep_ids, failed_only=a.failed_only, max_runs=a.max_runs)