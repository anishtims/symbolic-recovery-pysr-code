"""
final_checks.py -- regenerates every number that the final paper reports and that is
not already printed by an earlier script.  run from the repository root:
    python final_checks.py            # ~3-4 min (the oracle Monte Carlo dominates)
    python final_checks.py --quick    # skips the Monte Carlo parts

writes results/final_checks.txt (same text as printed).  needs only files that already
exist in results/ plus src/ and oracle_baseline.py.  no PySR run is needed.

sections
  A  paired PySR-vs-MLP statistics (exact Wilcoxon, Holm)
  B  MLP fit quality (train MSE / sigma^2) and chosen alpha
  C  why 'score' picks the line: successive log-loss ratios in the main hall of fame
  D  oracle on the 30 main datasets; PySR(default) vs OLS exact-recovery agreement
  E  simple-vs-simple decision error implied by D_KL vs the oracle's error
  F  sigma sweep: was the rational form ever beaten *by the search* (no search miss)?
  G  oracle with intercept models added (Monte Carlo, 300 datasets per setting)
"""
import argparse
import io
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm, wilcoxon

warnings.filterwarnings("ignore")
from src.datasets import generate_dataset            # noqa: E402
from oracle_baseline import FITTERS                   # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
SIG = {"Condition A (Info-Limited)": 0.01, "Condition B (Transition)": 0.02,
       "Condition C (Info-Rich)": 0.05}
XMAX = {"Condition A (Info-Limited)": 0.5, "Condition B (Transition)": 1.0,
        "Condition C (Info-Rich)": 2.0}
buf = io.StringIO()


def out(*a, **k):
    print(*a, **k)
    print(*a, file=buf, **k)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main(quick):
    R = "results/"
    # A
    out("=" * 78, "\nA. PySR vs MLP (paired, n = 10 per condition)\n", "=" * 78, sep="")
    v = pd.read_csv(R + "pysr_rules_vs_mlp.csv")
    fin = pd.read_csv(R + "final_results.csv")
    mfix = fin[fin.model == "MLP"][["condition", "replicate", "interpolation_mse", "extrapolation_mse"]]
    mfix = mfix.rename(columns={"interpolation_mse": "fix_interp", "extrapolation_mse": "fix_extrap"})
    d = v.merge(mfix, on=["condition", "replicate"])
    rows = []
    for c, g in d.groupby("condition"):
        for m in ("interp", "extrap"):
            a, b = g[f"pysr_best_{m}"].values, g[f"mlp_cv_alpha_{m}"].values
            p = wilcoxon(a, b, method="exact").pvalue
            a0, b0 = g[f"pysr_score_{m}"].values, g[f"fix_{m}"].values
            rows.append((c[:11], m, np.median(a), np.median(b), int((a < b).sum()), p,
                         np.median(a0), np.median(b0), int((a0 < b0).sum())))
    t = pd.DataFrame(rows, columns=["cond", "metric", "PySR_default_med", "MLP_cvalpha_med",
                                    "PySR_wins", "p_exact", "PySR_score_med", "MLP_fixed_med",
                                    "PySR_score_wins"])
    t["p_holm(6)"] = holm(t.p_exact.values)
    out(t.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    # B
    out("\n", "=" * 78, "\nB. MLP fit quality: median training MSE / sigma^2\n", "=" * 78, sep="")
    mf = fin[fin.model == "MLP"].copy()
    mf["r"] = mf.apply(lambda r: r.training_mse / SIG[r.condition] ** 2, axis=1)
    cv = pd.read_csv(R + "mlp_cv_refit_final.csv")
    out(pd.DataFrame({"fixed_alpha_1e-4": mf.groupby("condition").r.median(),
                      "cv_alpha": cv.groupby("condition").train_mse_over_sigma2.median()}).round(3).to_string())
    out("chosen alpha (counts):\n", cv.groupby("condition").alpha.value_counts().unstack(fill_value=0).to_string())
    out("all converged (fixed rerun / cv refit):", bool(fin[fin.model == "MLP"].converged.all()), bool(cv.converged.all()))

    # C
    out("\n", "=" * 78, "\nC. Main hall of fame: training MSE / sigma^2 and score-rule mechanism\n", "=" * 78, sep="")
    h = pd.read_csv(R + "hof_summary_500.csv")
    h["score_over_s2"] = h.score_loss / h.noise_variance
    h["best_over_s2"] = h.best_loss / h.noise_variance
    out(h.groupby("condition")[["score_over_s2", "best_over_s2"]].median().round(2).to_string())
    hr = pd.read_csv(R + "hof_rows_500.csv"); res = []
    for (c, r), g in hr.groupby(["condition", "replicate"]):
        g = g.set_index("complexity")
        if {1, 3, 5} <= set(g.index):
            res.append((c, g.loc[3, "score"], g.loc[5, "score"], g.loc[1, "loss"] / g.loc[3, "loss"],
                        g.loc[3, "loss"] / g.loc[5, "loss"]))
    m = pd.DataFrame(res, columns=["condition", "score_c3", "score_c5", "L1/L3", "L3/L5"])
    out(m.groupby("condition").median().round(3).to_string())
    out("replicates where score(c5) > score(c3):", m.assign(w=m.score_c5 > m.score_c3).groupby("condition").w.sum().to_dict())
    out("rational in hall of fame:", h.groupby("condition").rational_in_hof.sum().to_dict())

    # D
    out("\n", "=" * 78, "\nD. Oracle on the 30 main datasets; PySR(default) vs OLS\n", "=" * 78, sep="")
    o = pd.read_csv(R + "oracle_main_datasets.csv")
    short = {"A": "Condition A (Info-Limited)", "B": "Condition B (Transition)", "C": "Condition C (Info-Rich)"}
    o["c"] = o.condition.map(lambda z: short.get(z, z))
    o = o.sort_values(["c", "replicate"]).reset_index(drop=True)
    o["rat"] = o.bic_pick.isin(["rational1", "rational2"])
    hh = h.sort_values(["condition", "replicate"]).reset_index(drop=True)
    cmp_ = pd.DataFrame({"condition": hh.condition, "pysr_default_exact": hh.best_class == "Exact Symbolic",
                         "ols_exact": o.exact_1pct.values})
    cmp_["same"] = cmp_.pysr_default_exact == cmp_.ols_exact
    out("oracle BIC picks rational (of 10):", o.groupby("c").rat.sum().to_dict())
    out(cmp_.groupby("condition").agg(pysr_exact=("pysr_default_exact", "sum"), ols_exact=("ols_exact", "sum"),
                                      same_class=("same", "sum")).to_string())
    out("total: pysr_default_exact", int(cmp_.pysr_default_exact.sum()), " ols_exact", int(cmp_.ols_exact.sum()),
        " same_class", int(cmp_.same.sum()), "of 30")
    import sympy as sp
    x0 = sp.Symbol("x0")
    def b_of(expr):                       # expression of the form x/(x+b):  b = 1/f(1) - 1
        fn = sp.lambdify(x0, sp.sympify(str(expr), locals={"x0": x0}), "numpy")
        b1, b2 = 1 / float(fn(1.0)) - 1, 2 / float(fn(2.0)) - 2
        assert abs(b1 - b2) < 1e-6, "not of the form x/(x+b)"
        return b1
    cmp_["b_pysr_default"] = [b_of(e) for e in hh.best_expr]
    cmp_["b_ols"] = o.b_hat.values
    cmp_["abs_diff"] = (cmp_.b_pysr_default - cmp_.b_ols).abs()
    out("|b_PySR(default) - b_OLS|, max per condition:", cmp_.groupby("condition").abs_diff.max().map(lambda z: f"{z:.2e}").to_dict())
    mc = pd.read_csv(R + "oracle_montecarlo_summary.csv"); out(mc.round(4).to_string(index=False))

    # E
    out("\n", "=" * 78, "\nE. Simple-vs-simple error from D_KL vs oracle error (1 - P_rational_BIC)\n", "=" * 78, sep="")
    dk = {"A": 1.0266, "B": 5.0328, "C": 8.9056}
    e = pd.DataFrame({"D_KL": dk, "Phi(-sqrt(D/2))": {k: norm.cdf(-np.sqrt(v_ / 2)) for k, v_ in dk.items()},
                      "oracle_error_BIC": {k: 1 - mc.P_rational_by_BIC.iloc[i] for i, k in enumerate("ABC")}})
    out(e.round(4).to_string())
    oc = pd.read_csv(R + "sweep_oracle_curve.csv")
    oc["Phi(-sqrt(D/2))"] = norm.cdf(-np.sqrt(oc.dkl_quadratic / 2))
    out(oc[["sigma", "dkl_quadratic", "Phi(-sqrt(D/2))", "P_rational_BIC", "P_linear_BIC"]].round(3).to_string(index=False))

    # F
    out("\n", "=" * 78, "\nF. Sweep: runs WITHOUT the rational form in the hall of fame -- did the search miss it?\n", "=" * 78, sep="")
    S = pd.read_csv(R + "sweep_summary.csv"); H = pd.read_csv(R + "sweep_hof_rows.csv"); rec = []
    for _, s in S.iterrows():
        X, Y = generate_dataset(100, s.x_max, s.sigma, 1000 + int(s.replicate), 2000 + int(s.replicate))
        x = X.ravel()
        r_ = least_squares(lambda p: Y - x / (x + p[0]), [1.0], bounds=(1e-6, 100.0))
        Rm = float(r_.fun @ r_.fun) / len(Y)
        g = H[np.isclose(H.sigma, s.sigma) & (H.replicate == s.replicate)]
        L5 = g[g.complexity <= 5].loss.min()
        rec.append((s.sigma, bool(s.rational_in_hof), Rm < L5 * (1 - 1e-6)))
    f = pd.DataFrame(rec, columns=["sigma", "in_hof", "rational_fit_beats_hof_c<=5"])
    out(f[~f.in_hof].groupby("sigma").agg(n_without_rational=("in_hof", "size"),
                                         search_missed_better_expr=("rational_fit_beats_hof_c<=5", "sum")).to_string())
    out("total runs without rational:", int((~f.in_hof).sum()), "; search misses:", int(f[~f.in_hof]["rational_fit_beats_hof_c<=5"].sum()))

    if quick:
        open(R + "final_checks.txt", "w", encoding="utf-8").write(buf.getvalue()); return

    # G
    out("\n", "=" * 78, "\nG. Oracle P(rational by BIC) with intercept models added (300 datasets / setting)\n", "=" * 78, sep="")

    def aff(x, y, deg):
        Z = np.vander(x, deg + 1, increasing=True); c, *_ = np.linalg.lstsq(Z, y, rcond=None); r = y - Z @ c
        return float(r @ r), deg + 1

    def pick(x, y, aug):
        n = len(y); fits = {k: fn(x, y)[:2] for k, fn in FITTERS.items()}
        if aug:
            fits["affine"] = aff(x, y, 1); fits["affine_quad"] = aff(x, y, 2)
        bic = {k: n * np.log(v_[0] / n) + v_[1] * np.log(n) for k, v_ in fits.items()}
        return min(bic, key=bic.get)

    rng = np.random.default_rng(7); rows = []
    for name, xm, sg in [("A", .5, .01), ("B", 1., .02), ("C", 2., .05), ("sweep", .5, .05),
                         ("sweep", .5, .1), ("sweep", .5, .2), ("sweep", .5, .4)]:
        p0 = p1 = 0; M = 300
        for _ in range(M):
            sx, sn = rng.integers(10 ** 6, 10 ** 9, size=2)
            X, Y = generate_dataset(100, xm, sg, int(sx), int(sn)); x = X.ravel()
            p0 += pick(x, Y, False) in ("rational1", "rational2"); p1 += pick(x, Y, True) in ("rational1", "rational2")
        rows.append((name, xm, sg, p0 / M, p1 / M))
    out(pd.DataFrame(rows, columns=["setting", "x_max", "sigma", "P_rational_original", "P_rational_with_intercepts"]).round(3).to_string(index=False))

    # H
    out("\n", "=" * 78, "\nH. Best straight line as competitor (analytic) and score-rule condition\n", "=" * 78, sep="")
    from scipy.integrate import quad
    f_ = lambda x: x / (1 + x)
    def line_stats(X, s, N=100):
        b1 = X**2 / 2 - X + np.log1p(X); a = 3 * b1 / X**3
        mse = quad(lambda x: (f_(x) - a * x) ** 2, 0, X)[0] / X
        mean = quad(f_, 0, X)[0] / X; var = quad(lambda x: (f_(x) - mean) ** 2, 0, X)[0] / X
        idm = quad(lambda x: (f_(x) - x) ** 2, 0, X)[0] / X
        L1, L3, L5 = min(var, idm) + s * s, mse + s * s, s * s
        return a, N * mse / (2 * s * s), 1 - mse / var, L3 ** 2 / (L1 * L5)
    rows = [(n_, *line_stats(X_, s_)) for n_, X_, s_ in [("A", .5, .01), ("B", 1., .02), ("C", 2., .05)]]
    out(pd.DataFrame(rows, columns=["cond", "slope", "D_L", "var_explained", "L3^2/(L1*L5)"]).round(3).to_string(index=False))
    oc2 = pd.read_csv(R + "sweep_oracle_curve.csv")
    oc2["D_L"] = [line_stats(.5, s_)[1] for s_ in oc2.sigma]; oc2["Phi"] = norm.cdf(np.sqrt(oc2.D_L / 2))
    oc2["gap"] = oc2.P_rational_BIC - oc2.Phi
    out(oc2[["sigma", "D_L", "Phi", "P_rational_BIC", "gap"]].round(3).to_string(index=False))
    out("max |gap| =", round(float(oc2.gap.abs().max()), 3))
    from scipy.optimize import brentq
    out("sigma where D_L = 5.411 (X_max = 0.5):", round(brentq(lambda s_: line_stats(.5, s_)[1] - 5.411, .01, .2), 4))
    S2 = pd.read_csv(R + "sweep_summary.csv"); H2 = pd.read_csv(R + "sweep_hof_rows.csv")
    q = S2[np.isclose(S2.sigma, .02)]
    l3 = [H2[np.isclose(H2.sigma, .02) & (H2.replicate == r_) & (H2.complexity == 3)].loss.iloc[0] for r_ in q.replicate]
    out("sigma=0.02: median min loss / sigma^2 = %.3f ; median line loss / sigma^2 = %.3f ; ratio = %.2f" % (
        (q.min_loss / q.noise_variance).median(), np.median(l3) / .0004, np.median(l3) / q.min_loss.median()))

    # I
    out("\n", "=" * 78, "\nI. Sweep classification counts, exactness sets, first MLP run vs rerun\n", "=" * 78, sep="")
    out("default-rule pick class by sigma:\n", pd.crosstab(S2.sigma, S2.best_class).to_string())
    out("oracle AIC picks rational (of 30 main datasets):", int(pd.read_csv(R + "oracle_main_datasets.csv").aic_pick.isin(["rational1", "rational2"]).sum()))
    q = q.sort_values("replicate")
    out("sigma=0.02: default-rule Exact set == oracle exact set:", bool(((q.best_class == "Exact Symbolic").values == q.oracle_exact.values).all()),
        int((q.best_class == "Exact Symbolic").sum()), int(q.oracle_exact.sum()))
    first = pd.read_csv(R + "main_results.csv"); first = first[first.model.astype(str).str.contains("MLP")].sort_values(["condition", "replicate"]).reset_index(drop=True)
    rer = pd.read_csv(R + "mlp_results_v2.csv").sort_values(["condition", "replicate"]).reset_index(drop=True)
    chg = (first.interpolation_mse - rer.interpolation_mse).abs() > 1e-12
    out("MLP fits changed by the rerun, by condition:", pd.Series(chg.values).groupby(first.condition.values).sum().to_dict())
    for c_ in SIG:
        a_ = first[first.condition == c_]; b_ = rer[rer.condition == c_]
        out(c_[:11], "median interp first %.3g -> rerun %.3g ; extrap %.3g -> %.3g ; train/sigma2 %.3f -> %.3f" % (
            a_.interpolation_mse.median(), b_.interpolation_mse.median(), a_.extrapolation_mse.median(),
            b_.extrapolation_mse.median(), (a_.training_mse / SIG[c_] ** 2).median(), (b_.training_mse / SIG[c_] ** 2).median()))
    open(R + "final_checks.txt", "w", encoding="utf-8").write(buf.getvalue())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
