"""
Analyse the saved hall-of-fame tables of one law (everything the paper reports for x/(1+x), for another law).

    python analyze_law.py --law hill2 --stage main
    python analyze_law.py --law hill2 --stage sweep
    python analyze_law.py --law hill2 --stage main --mock       # analyse the dry-run file (not real results)
    python analyze_law.py --law hill2 --stage main --oracle-reps 200   # faster Monte Carlo

reports, per condition:
  1. is the law in the hall of fame at all (search)
  2. what each selection rule returns: score, best(tau), accuracy  (selection)
  3. what the least-squares oracle (BIC) returns on the same data  (information), its Monte Carlo accuracy,
     and the likelihood-ratio prediction Phi(sqrt(D/2)) for the declared competitor
  4. the score-rule prediction made BEFORE running (results/predictions_<law>.csv) against what happened
  5. for runs WITHOUT the law in the hall of fame: could the law have been stored? (displacement test)
  6. exact-constant agreement between PySR (default rule) and least squares

outputs: results/<law>_<stage>_analysis.txt and results/<law>_<stage>_perrun.csv
"""

import argparse
import io
import os
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import norm

import lawfit
from laws import FAMILY, KL_REFERENCE, LAWS, classify, competitor_projection, d_kl, predict, predict_revised

TAUS = (1.1, 1.25, 1.5, 2.0, 3.0, 5.0)


def pick(eq, rule, tau=1.5):
    if rule == "accuracy":
        return eq.loc[eq["loss"].idxmin()]
    if rule == "score":
        return eq.loc[eq["score"].idxmax()]
    ok = eq[eq["loss"] <= tau * eq["loss"].min()]
    return ok.loc[ok["score"].idxmax()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--law", required=True, choices=[k for k in LAWS if k != "mm"])
    ap.add_argument("--stage", required=True, choices=["pilot", "main", "sweep"])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--oracle-reps", type=int, default=1000)
    ap.add_argument("--no-oracle-mc", action="store_true")
    ap.add_argument("--dir", default="results")
    a = ap.parse_args()

    law = LAWS[a.law]
    tag = f"{a.law}_{a.stage}" + ("_MOCK" if a.mock else "")
    import glob
    files = [f"{a.dir}/{tag}_hof.csv"] + sorted(glob.glob(f"{a.dir}/{tag}_cond-*_hof.csv"))
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise SystemExit(f"no hall-of-fame file found for {tag} in {a.dir}")
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print("reading:", ", ".join(os.path.basename(f) for f in files))
    buf = io.StringIO()

    def out(*args):
        print(*args)
        print(*args, file=buf)

    out(f"LAW {a.law}: f = {law.label}   competitor (declared) {law.comp_label}   stage {a.stage}"
        + ("   *** MOCK DATA: dry run, not real results ***" if a.mock else ""))

    cache = {}

    def cls(expr, xm, s):
        k = (expr, xm, s)
        if k not in cache:
            cache[k] = classify(law, expr, xm, s)
        return cache[k]

    rows["cls"] = [cls(e, xm, s) for e, xm, s in zip(rows.expr, rows.x_max, rows.sigma)]

    per = []
    for (cond, rep), eq in rows.groupby(["condition", "replicate"], sort=False):
        eq = eq.sort_values("complexity").reset_index(drop=True)
        xm, s = float(eq.x_max.iloc[0]), float(eq.sigma.iloc[0])
        fam = eq[eq.cls.isin(FAMILY)]
        r = {"condition": cond, "replicate": int(rep), "x_max": xm, "sigma": s,
             "law_in_hof": len(fam) > 0, "min_family_complexity": int(fam.complexity.min()) if len(fam) else np.nan,
             "hof_size": len(eq), "min_loss": eq.loss.min()}
        for rule, tau in [("score", None), ("accuracy", None)] + [("best", t) for t in TAUS]:
            row = pick(eq, rule, tau or 1.5)
            key = rule if rule != "best" else f"best_{tau}"
            r[f"{key}_class"] = row.cls
            r[f"{key}_complexity"] = int(row.complexity)
            r[f"{key}_loss"] = float(row.loss)
            r[f"{key}_expr"] = row.expr
        # displacement test for runs without the law
        if not len(fam):
            X, Y = lawfit.generate(law, 100, xm, s, 1000 + int(rep), 2000 + int(rep))
            fit = [f for n_, k, role, f in lawfit.MODELS[a.law] if n_ == "law1"][0](X.ravel(), Y)
            law_loss = fit[0] / 100
            small = eq[eq.complexity <= law.complexities[2]]
            r["law1_best_loss"] = law_loss
            r["small_expr_best_loss"] = float(small.loss.min()) if len(small) else np.nan
            r["displaced"] = bool(len(small) and small.loss.min() <= law_loss * (1 + 1e-9))
            r["displacement_gap_pct"] = 100 * (law_loss - small.loss.min()) / law_loss if len(small) else np.nan
            r["slot_class"] = (small.sort_values("complexity").cls.iloc[-1] if len(small) else "(none)")
        # oracle on the same dataset
        X, Y = lawfit.generate(law, 100, xm, s, 1000 + int(rep), 2000 + int(rep))
        o = lawfit.oracle_dataset(law, X.ravel(), Y)
        r.update({f"oracle_{k}": v for k, v in o.items()})
        per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(f"{a.dir}/{tag}_perrun.csv", index=False)

    conds = list(dict.fromkeys(per.condition))
    nrep = per.groupby("condition").size()

    def count(df, col, exact=False):
        fam = df[col].isin(FAMILY)
        s = f"{int(fam.sum())}"
        return s + (f" ({int((df[col] == 'Exact Symbolic').sum())})" if exact else "")

    out("\n=== 1-2. Search and selection: runs (family count, exact count in parentheses) ===")
    hdr = f"{'condition':<14}{'n':>3} {'D_comp':>9} {'R2':>6} | {'in hof':>6} {'score':>9} {'accur.':>9} " + \
          " ".join(f"{'tau=' + str(t):>9}" for t in TAUS)
    out(hdr)
    for c in conds:
        d = per[per.condition == c]
        xm, s = float(d.x_max.iloc[0]), float(d.sigma.iloc[0])
        _, mse, r2 = competitor_projection(law, xm)
        line = f"{c:<14}{len(d):>3} {d_kl(mse, s):>9.1f} {r2:>6.3f} | {int(d.law_in_hof.sum()):>6} " \
               f"{count(d, 'score_class', True):>9} {count(d, 'accuracy_class', True):>9} " + \
               " ".join(f"{count(d, f'best_{t}_class', True):>9}" for t in TAUS)
        out(line)

    out("\n=== 3. Oracle on the same datasets, Monte Carlo accuracy, and the likelihood-ratio prediction ===")
    out(f"{'condition':<14}{'oracle BIC picks law':>22} {'MC P(law)':>10} {'MC P(comp.)':>12} {'LR prediction':>14} "
        f"{'MC P(exact)':>12} {'param SD':>9}")
    mc_rows = []
    for c in conds:
        d = per[per.condition == c]
        xm, s = float(d.x_max.iloc[0]), float(d.sigma.iloc[0])
        _, mse, _ = competitor_projection(law, xm)
        lr = float(norm.cdf(np.sqrt(d_kl(mse, s) / 2)))
        if a.no_oracle_mc:
            mc = {"P_law_BIC": np.nan, "P_competitor_BIC": np.nan, "P_exact_law1": np.nan, "law1_param_sd": np.nan}
        else:
            mc = lawfit.oracle_mc(law, xm, s, reps=a.oracle_reps)
        mc_rows.append({"condition": c, **mc, "LR_prediction": lr})
        out(f"{c:<14}{int(d.oracle_bic_law.sum()):>14} of {len(d):<4}{mc['P_law_BIC']:>10.3f}{mc['P_competitor_BIC']:>12.3f}"
            f"{lr:>14.3f}{mc['P_exact_law1']:>12.3f}{mc['law1_param_sd']:>9.4f}")
    pd.DataFrame(mc_rows).to_csv(f"{a.dir}/{tag}_oracle_mc.csv", index=False)

    out("\n=== 4. Score-rule predictions vs what happened ===")
    out("(a) ORIGINAL prediction (results/predictions_<law>.csv, made before the pilot; assumed rows at complexities "
        + str((1, 3, 5, 9) if a.law == 'hill2' else law.complexities) + ")")
    out("(b) REVISED prediction (made after the pilot, before the main runs; hill2 only), using the rows PySR stored in the pilot")
    out(f"{'condition':<14}{'original':>12}{'revised: score pick':>30}{'revised: default':>20} | {'observed: score pick (median cx)':>34} {'score returned law':>20}")
    for c in conds:
        d = per[per.condition == c]
        xm, s = float(d.x_max.iloc[0]), float(d.sigma.iloc[0])
        orig = "n/a"
        op = os.path.join(a.dir, f"predictions_{a.law}.csv")
        if os.path.exists(op):
            od = pd.read_csv(op)
            if c in set(od.condition):
                orig = str(od[od.condition == c].pred_score_rule.iloc[0])
        r = predict_revised(law, xm, s)
        rs = r["pred_score_rule"] if r else "n/a"
        rd = r["pred_default_rule"] if r else "n/a"
        out(f"{c:<14}{orig:>12}{rs:>30}{rd:>20} | {float(d.score_complexity.median()):>34.1f} "
            f"{int(d.score_class.isin(FAMILY).sum()):>14} of {len(d):<3}")
    out("(a mismatch is a finding, not a verification error)")

    out("\n=== 5. Displacement test: runs wihout the law in the hall of fame ===")
    ab = per[~per.law_in_hof].copy()
    if len(ab):
        ab["displaced"] = ab["displaced"].astype(bool)
    if len(ab) == 0:
        out("every run has the law in its hall of fame")
    else:
        out(f"{len(ab)} of {len(per)} runs lack the law; in {int(ab.displaced.sum())} of them an expression of complexity <= "
            f"{law.complexities[2]} fits at least as well as the best-fitting one-parameter law (so the law could not be stored)")
        out(f"gap (% by which the best law fit is worse): median {ab.displacement_gap_pct.median():.2f}, "
            f"min {ab.displacement_gap_pct.min():.2f}, max {ab.displacement_gap_pct.max():.2f}")
        notd = ab[~ab.displaced]
        if len(notd):
            out(f"!! {len(notd)} runs where the law's best fit is better than every small stored expression: "
                "these are candidate search misses (check with more iterations): "
                + ", ".join(f"{r.condition}/rep{r.replicate}" for r in notd.itertuples()))
        out("slot class counts: " + ", ".join(f"{k} {v}" for k, v in ab.slot_class.value_counts().items()))
        out("per condition (absent runs / runs): " + ", ".join(
            f"{c} {int((~per[per.condition == c].law_in_hof).sum())}/{int((per.condition == c).sum())}" for c in conds))

    out("\n=== 6. Exact-constant agreement: PySR (default rule, tau=1.5) vs least squares ===")
    out("Compare PySR with the least-squares fit that has the same number of free constants as PySR's selected expression:")
    out("one-parameter law if PySR's expression has 1 constant (hill2), free-coefficient law if it has as many as the template (velocity: 3).")
    import sympy as sp
    X0 = sp.Symbol("x0")

    def nconst(e):
        try:
            return len(sp.sympify(str(e), locals={"x0": X0, "x": X0}).atoms(sp.Float))
        except Exception:
            return -1

    for c in conds:
        d = per[per.condition == c]
        py = d["best_1.5_class"] == "Exact Symbolic"
        l1 = d.oracle_law1_exact.astype(bool)
        lf = d.oracle_lawfree_exact.astype(bool)
        fam = d[d["best_1.5_class"].isin(FAMILY)]
        k = int(np.median([nconst(e) for e in fam["best_1.5_expr"]])) if len(fam) else -1
        out(f"{c:<14} PySR exact {int(py.sum()):>3} (selected expressions have {k} constants) | LS one-parameter exact {int(l1.sum()):>3} "
            f"(same on {int((py == l1).sum())} of {len(d)}) | LS free-coefficient exact {int(lf.sum()):>3} (same on {int((py == lf).sum())} of {len(d)})")

    out("\n=== 7. Training loss of the picks, in units of sigma^2 (medians) ===")
    for c in conds:
        d = per[per.condition == c]
        s2 = float(d.sigma.iloc[0]) ** 2
        out(f"{c:<14} score pick {float((d.score_loss / s2).median()):6.2f}   default pick {float((d['best_1.5_loss'] / s2).median()):6.2f}"
            f"   lowest loss {float((d.min_loss / s2).median()):6.2f}")

    with open(f"{a.dir}/{tag}_analysis.txt", "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"\nSaved {a.dir}/{tag}_analysis.txt, {tag}_perrun.csv, {tag}_oracle_mc.csv")


if __name__ == "__main__":
    main()