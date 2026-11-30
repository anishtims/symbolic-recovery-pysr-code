"""
recompute every number quoted in the "Two further laws" section from the result files.
every line prints PASS, or CHECK when a recomputed value differs from the paper.
files read:
  results/hill2_main_perrun.csv, results/hill2_main_oracle_mc.csv
  results/velocity_main_perrun.csv, results/velocity_main_oracle_mc.csv
  results/velocity_main_cond-A_hof.csv, ..._cond-B_hof.csv, ..._cond-C_hof.csv     (score comparison)
  results_it500/velocity_main_perrun.csv                                             (budget check)
  results/predictions_hill2.csv, results/predictions_velocity.csv, results/predictions_hill2_revised.csv
output is also saved to results/verify_newlaws_numbers.txt.
"""

import glob
import os
import traceback

import numpy as np
import pandas as pd

from laws import FAMILY, LAWS, classify, competitor_projection, d_kl

OUT = []


def emit(status, label, expected="", actual=""):
    line = f"{status:8s} {label}"
    if expected != "" or actual != "":
        line += f" | paper: {expected} | recomputed: {actual}"
    print(line)
    OUT.append(line)


def check(label, expected, actual, tol=None, rel=None):
    try:
        if tol is not None:
            ok = abs(actual - expected) <= tol
        elif rel is not None:
            ok = abs(actual - expected) <= abs(expected) * rel
        else:
            ok = expected == actual
    except Exception:
        ok = False
    shown = actual if isinstance(actual, (int, str, bool)) else round(float(actual), 5)
    emit("PASS" if ok else "CHECK", label, expected, shown)


def section(title):
    def deco(fn):
        print(f"\n=== {title} ===")
        OUT.append(f"\n=== {title} ===")
        try:
            fn()
        except FileNotFoundError as exc:
            emit("SKIPPED", f"missing file {exc.filename}")
        except Exception as exc:
            emit("ERROR", f"{type(exc).__name__}: {exc}")
            OUT.append(traceback.format_exc())
        return fn
    return deco


def fam(s):
    return s.isin(FAMILY)


def by(df, c):
    return df[df.condition == c]


R = "results/"
CONDS = "ABC"


@section("Design: divergence D between each law and its declared competitor")
def s_design():
    exp = {"hill2": (438.6, 160.5, 126.4), "velocity": (299.4, 74.8, 481.7)}
    for name, vals in exp.items():
        law = LAWS[name]
        for (cn, xm, sg), v in zip(law.conditions, vals):
            _, mse, _ = competitor_projection(law, xm)
            check(f"{name} {cn}: D (x_max={xm}, sigma={sg})", v, d_kl(mse, sg), tol=0.06)


@section("Hill equation (500 iterations)")
def s_hill():
    d = pd.read_csv(R + "hill2_main_perrun.csv")
    mc = pd.read_csv(R + "hill2_main_oracle_mc.csv").set_index("condition")
    check("runs", 30, len(d))
    check("law in hall of fame (A,B,C)", "10,10,10", ",".join(str(int(by(d, c).law_in_hof.sum())) for c in CONDS))
    check("law at complexity 7 in all 30 runs", 30, int((d.min_family_complexity == 7).sum()))
    check("score rule returns the law (A,B,C)", "0,0,0", ",".join(str(int(fam(by(d, c).score_class).sum())) for c in CONDS))
    check("score pick has complexity 3 in all 30 runs", 30, int((d.score_complexity == 3).sum()))
    check("minimum-loss rule returns the law (total)", 0, int(fam(d.accuracy_class).sum()))
    check("default rule returns the law (A,B,C)", "10,10,10", ",".join(str(int(fam(by(d, c)["best_1.5_class"]).sum())) for c in CONDS))
    check("default rule exact (A,B,C)", "7,4,5", ",".join(str(int((by(d, c)["best_1.5_class"] == "Exact Symbolic").sum())) for c in CONDS))
    for t, e in {"1.1": 28, "1.25": 30, "1.5": 30, "2.0": 25, "3.0": 15, "5.0": 4}.items():
        check(f"default rule family total at tau={t}", e, int(fam(d[f"best_{t}_class"]).sum()))
    check("tau=2 in condition B", 5, int(fam(by(d, "B")["best_2.0_class"]).sum()))
    sig = {"A": 0.01, "B": 0.02, "C": 0.02}
    check("median training loss / sigma^2, score pick (A,B,C)", "9.82,4.17,3.52",
          ",".join(f"{float((by(d, c).score_loss / sig[c] ** 2).median()):.2f}" for c in CONDS))
    check("median training loss / sigma^2, default pick (A,B,C)", "0.96,0.95,0.94",
          ",".join(f"{float((by(d, c)['best_1.5_loss'] / sig[c] ** 2).median()):.2f}" for c in CONDS))
    check("oracle BIC picks the law on the 30 datasets", 30, int(d.oracle_bic_law.sum()))
    check("oracle Monte Carlo P(law) (A,B,C)", "1.000,1.000,1.000", ",".join(f"{mc.loc[c, 'P_law_BIC']:.3f}" for c in CONDS))
    py = d["best_1.5_class"] == "Exact Symbolic"
    check("PySR vs one-parameter least squares: same exact classification (of 30)", 30, int((py == d.oracle_law1_exact.astype(bool)).sum()))
    check("PySR vs least squares exact count (total of 7+4+5)", 16, int(py.sum()))


@section("Velocity law (1500 iterations)")
def s_vel():
    d = pd.read_csv(R + "velocity_main_perrun.csv")
    mc = pd.read_csv(R + "velocity_main_oracle_mc.csv").set_index("condition")
    sig = {"A": 0.01, "B": 0.02, "C": 0.02}
    check("runs", 30, len(d))
    check("law in hall of fame (A,B,C)", "10,9,10", ",".join(str(int(by(d, c).law_in_hof.sum())) for c in CONDS))
    check("law first stored at complexity 7 (of 30)", 24, int((d.min_family_complexity == 7).sum()))
    check("law first stored at complexity 9 (of 30)", 5, int((d.min_family_complexity == 9).sum()))
    check("law absent (of 30)", 1, int((~d.law_in_hof).sum()))
    check("score rule returns the law (A,B,C)", "10,2,7", ",".join(str(int(fam(by(d, c).score_class).sum())) for c in CONDS))
    check("score rule exact (A,B,C)", "3,1,1", ",".join(str(int((by(d, c).score_class == "Exact Symbolic").sum())) for c in CONDS))
    check("condition B: score rule returns the affine row (complexity 5)", 8, int((by(d, "B").score_complexity == 5).sum()))
    cub = by(d, "C").score_expr.astype(str).str.contains(r"x0\*\*3")
    check("condition C: score rule returns a cubic", 3, int(cub.sum()))
    check("default rule returns the law (A,B,C)", "10,7,9", ",".join(str(int(fam(by(d, c)["best_1.5_class"]).sum())) for c in CONDS))
    check("default rule exact (A,B,C)", "3,1,3", ",".join(str(int((by(d, c)["best_1.5_class"] == "Exact Symbolic").sum())) for c in CONDS))
    fails = d[~fam(d["best_1.5_class"])]
    check("runs where the default rule fails", "B3,B5,B6,C9", ",".join(f"{r.condition}{r.replicate}" for r in fails.itertuples()))
    check("median training loss / sigma^2, score pick (A,B,C)", "0.95,2.13,1.06",
          ",".join(f"{float((by(d, c).score_loss / sig[c] ** 2).median()):.2f}" for c in CONDS))
    check("median training loss / sigma^2, default pick (A,B,C)", "0.95,0.93,0.96",
          ",".join(f"{float((by(d, c)['best_1.5_loss'] / sig[c] ** 2).median()):.2f}" for c in CONDS))
    # the failures in condition B and C
    b = by(d, "B").set_index("replicate")
    for rep, e in {3: 9.1, 6: 0.5}.items():
        stored = float(b.loc[rep, "best_1.5_loss"])
        law = float(b.loc[rep, "oracle_law1_rss"]) / 100
        check(f"B{rep}: stored complexity-7 loss above the best fit of the law (%)", e, 100 * (stored - law) / law, tol=0.06)
        check(f"B{rep}: the stored complexity-7 expression is a quadratic", True, "x0**2" in str(b.loc[rep, "best_1.5_expr"]))
    check("B5: law absent and a stored quadratic is below the best law fit by (%)", 3.96, float(b.loc[5, "displacement_gap_pct"]), tol=0.006)
    c9 = by(d, "C").set_index("replicate").loc[9]
    check("C9: stored cubic loss / lowest loss", 1.42, float(c9["best_1.5_loss"] / c9["min_loss"]), tol=0.006)
    check("oracle BIC picks the law on the 30 datasets", 30, int(d.oracle_bic_law.sum()))
    check("oracle Monte Carlo P(law) (A,B,C)", "1.000,0.993,1.000", ",".join(f"{mc.loc[c, 'P_law_BIC']:.3f}" for c in CONDS))
    # exact constants
    py = d["best_1.5_class"] == "Exact Symbolic"
    lf = d.oracle_lawfree_exact.astype(bool)
    check("free-coefficient least squares exact (A,B,C)", "4,2,7", ",".join(str(int(lf[d.condition == c].sum())) for c in CONDS))
    check("PySR vs free-coefficient least squares: same classification (A,B,C)", "7,7,6",
          ",".join(str(int((py == lf)[d.condition == c].sum())) for c in CONDS))
    check("PySR vs free-coefficient least squares: same classification (total)", 20, int((py == lf).sum()))
    check("one-parameter structure: Monte Carlo P(exact) (A,B,C)", "1.000,1.000,1.000", ",".join(f"{mc.loc[c, 'P_exact_law1']:.3f}" for c in CONDS))

    files = sorted(glob.glob(R + "velocity_main_cond-*_hof.csv"))
    if files:
        rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        win = {c: [] for c in CONDS}
        for (c, rep), g in rows.groupby(["condition", "replicate"]):
            g = g.sort_values("complexity")
            sg = float(g.sigma.iloc[0])
            cl = [classify(LAWS["velocity"], e, float(g.x_max.iloc[0]), sg) for e in g.expr]
            famrows = g[[x in FAMILY for x in cl]]
            c5 = g[g.complexity == 5]
            if len(famrows) and len(c5):
                win[c].append(float(famrows.score.iloc[0]) > float(c5.score.iloc[0]))
        check("condition A: law's score exceeds the affine row's (runs with the law stored)", "10 of 10", f"{sum(win['A'])} of {len(win['A'])}")
        check("condition B: law's score exceeds the affine row's (runs with the law stored)", "2 of 9", f"{sum(win['B'])} of {len(win['B'])}")
    else:
        emit("SKIPPED", "velocity hall-of-fame files not found (score comparison)")


@section("Velocity law, condition A at 500 iterations (budget check)")
def s_budget():
    d = pd.read_csv("results_it500/velocity_main_perrun.csv")
    check("runs", 10, len(d))
    check("law in hall of fame", 9, int(d.law_in_hof.sum()))
    check("score rule returns the law", 5, int(fam(d.score_class).sum()))
    check("default rule returns the law", 6, int(fam(d["best_1.5_class"]).sum()))
    ab = d[~d.law_in_hof]
    check("absent runs", 1, len(ab))
    if len(ab):
        r = ab.iloc[0]
        check("stored expressions of at most 7 nodes: loss / best fit of the law", 1.48, float(r.small_expr_best_loss / r.law1_best_loss), tol=0.006)


@section("Predictions on file")
def s_pred():
    for name in ("hill2", "velocity"):
        p = pd.read_csv(R + f"predictions_{name}.csv")
        check(f"{name}: original score-rule predictions (A,B,C)", "competitor,competitor,law", ",".join(p.pred_score_rule))
    # post hoc: the two-row criterion with the complexities observed in the pilot, against the observed majority
    from laws import predict
    for name in ("hill2", "velocity"):
        d = pd.read_csv(R + f"{name}_main_perrun.csv")
        obs = ["law" if fam(by(d, c).score_class).sum() > 5 else "competitor" for c in CONDS]
        law = LAWS[name]
        got = [predict(law, xm, sg)["pred_score_rule"] for _, xm, sg in law.conditions]
        check(f"{name}: post hoc two-row criterion vs observed majority (A,B,C)", ",".join(obs), ",".join(got))
    r = pd.read_csv(R + "predictions_hill2_revised.csv")
    check("hill2 revised: predicted score-rule pick complexity (A,B,C)", "3,3,3", ",".join(str(int(x)) for x in r.pred_score_pick_complexity))
    check("hill2 revised: predicted default-rule pick complexity (A,B,C)", "7,7,7", ",".join(str(int(x)) for x in r.pred_default_pick_complexity))


n_pass = sum(1 for l in OUT if l.startswith("PASS"))
n_chk = sum(1 for l in OUT if l.startswith(("CHECK", "ERROR")))
n_skip = sum(1 for l in OUT if l.startswith("SKIPPED"))
summary = f"\nSUMMARY: {n_pass} PASS, {n_chk} CHECK/ERROR, {n_skip} SKIPPED"
print(summary)
OUT.append(summary)
os.makedirs(R, exist_ok=True)
with open(R + "verify_newlaws_numbers.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT))