"""
recompute the numbers quoted in the paper from the result files and compare them with the values written
in the paper. every line prints PASS, or CHECK when a recomputed value differs from the paper.
    python verify_paper_numbers.py

a section whose input file is missing is reported as SKIPPED; output is also saved to
results/verify_paper_numbers.txt

files read (results/):
hof_summary_500.csv, hof_rows_500.csv, selection_rule_recovery.csv,
pysr_rules_vs_mlp.csv, final_results.csv, mlp_cv_refit_final.csv, oracle_montecarlo_summary.csv,
oracle_main_datasets.csv, sweep_summary.csv, sweep_rules.csv, sweep_hof_rows.csv, sweep_oracle_curve.csv,
pilot_results.csv, main_results.csv, mlp_results_v2.csv, budget_calibration.csv, robustness_calibration.csv
"""

import os
import sys
import traceback

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import quad
from scipy.stats import norm, wilcoxon

R = "results/"
OUT = []
X0 = sp.Symbol("x0")
FAMILY = {"Exact Symbolic", "Structural"}
COND = {"A": (0.5, 0.01), "B": (1.0, 0.02), "C": (2.0, 0.05)}


def emit(status, label, expected="", actual=""):
    line = f"{status:8s} {label}"
    if expected != "" or actual != "":
        line += f" | paper: {expected} | recomputed: {actual}"
    print(line)
    OUT.append(line)


def check(label, expected, actual, rel=None, tol=None):
    try:
        if rel is not None:
            ok = abs(actual - expected) <= abs(expected) * rel
        elif tol is not None:
            ok = abs(actual - expected) <= tol
        else:
            ok = expected == actual
    except Exception:
        ok = False
    shown = actual if isinstance(actual, (int, str, bool)) else round(float(actual), 6)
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


def val(expr_str, x=1.0):
    e = sp.sympify(str(expr_str), locals={"x0": X0, "x": X0})
    return float(e.subs(X0, x))


def same_function(a, b):
    g = np.linspace(0.01, 5.0, 60)
    fa = sp.lambdify(X0, sp.sympify(str(a), locals={"x0": X0, "x": X0}), "numpy")
    fb = sp.lambdify(X0, sp.sympify(str(b), locals={"x0": X0, "x": X0}), "numpy")
    return bool(np.allclose(np.broadcast_to(fa(g), g.shape), np.broadcast_to(fb(g), g.shape), rtol=1e-6, atol=1e-9))


def letter(c):
    return c.split()[1]


def sub(df, c):
    return df[df.condition.str.startswith(f"Condition {c}")]


def f_(x):
    return x / (1.0 + x)


def line_stats(xm):
    m = lambda g: quad(g, 0, xm)[0] / xm
    mu = m(f_)
    var = m(lambda x: (f_(x) - mu) ** 2)
    ident = m(lambda x: (f_(x) - x) ** 2)
    a = quad(lambda x: x * f_(x), 0, xm)[0] / (xm**3 / 3)
    lin = m(lambda x: (f_(x) - a * x) ** 2)
    return var, ident, lin, a


def dkl_line(xm, s, n=100):
    return n * line_stats(xm)[2] / (2 * s * s)


def dkl_quad(xm, s, n=100):
    X = xm
    M = np.array([[X**3 / 3, X**4 / 4], [X**4 / 4, X**5 / 5]])
    b = np.array([X**2 / 2 - X + np.log1p(X), X**3 / 3 - X**2 / 2 + X - np.log1p(X)])
    a = np.linalg.solve(M, b)
    mse = quad(lambda x: (f_(x) - a[0] * x - a[1] * x * x) ** 2, 0, X)[0] / X
    return n * mse / (2 * s * s)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@section("Table 1 and Section 3: analytic quantities")
def s_analytic():
    for c, (xm, s) in COND.items():
        check(f"D_Q, {c}", {"A": 1.03, "B": 5.03, "C": 8.91}[c], dkl_quad(xm, s), tol=0.006)
        check(f"D_L, {c}", {"A": 128.2, "B": 223.5, "C": 168.4}[c], dkl_line(xm, s), tol=0.06)
        check(f"best-line slope, {c}", {"A": 0.731, "B": 0.579, "C": 0.412}[c], line_stats(xm)[3], tol=0.0006)
    check("5% reference level", 5.41, 2 * norm.ppf(0.95) ** 2, tol=0.005)
    check("sigma at which D_L = 5.41 (X_max=0.5)", 0.049, float(np.sqrt(dkl_line(0.5, 1.0) / 5.411)), tol=0.0005)
    check("Wilson upper bound for 0/10", 0.278, wilson(0, 10)[1], tol=0.0006)
    check("Wilson lower bound for 10/10", 0.722, wilson(10, 10)[0], tol=0.0006)


@section("Section 5.1: hall of fame and selection rules (A-C)")
def s_rules():
    h = pd.read_csv(R + "hof_summary_500.csv")
    for c in "ABC":
        check(f"rational form in hall of fame, {c}", 10, int(sub(h, c).rational_in_hof.sum()))
    r = pd.read_csv(R + "selection_rule_recovery.csv")
    exp = {("A", "score"): (0, 0), ("B", "score"): (0, 0), ("C", "score"): (10, 4),
           ("A", "accuracy"): (0, 0), ("B", "accuracy"): (0, 0), ("C", "accuracy"): (0, 0),
           ("A", "best_f1.1"): (8, 7), ("B", "best_f1.1"): (7, 3), ("C", "best_f1.1"): (5, 3),
           ("A", "best_f5.0"): (1, 1), ("B", "best_f5.0"): (10, 5), ("C", "best_f5.0"): (10, 4)}
    for f in ("best_f1.25", "best_f1.5", "best_f2.0", "best_f3.0"):
        exp.update({("A", f): (10, 9), ("B", f): (10, 5), ("C", f): (10, 4)})
    for (c, rule), (fam, ex) in exp.items():
        row = sub(r, c)
        row = row[row.rule == rule].iloc[0]
        check(f"{rule}, {c}: family / exact", f"{fam}/{ex}", f"{int(row.structural_family)}/{int(row.exact)}")
    for c, (lo, hi) in {"A": (0.721, 0.749), "B": (0.568, 0.599)}.items():
        sl = [val(e) for e in sub(h, c).score_expr]
        check(f"score slopes {c}: min", lo, min(sl), tol=0.0006)
        check(f"score slopes {c}: max", hi, max(sl), tol=0.0006)
        check(f"score picks are lines through the origin, {c}", True,
              all(abs(val(e, 2.0) - 2 * val(e, 1.0)) < 1e-6 for e in sub(h, c).score_expr))
    check("accuracy picks: smallest complexity", 13, int(h.accuracy_complexity.min()))
    check("accuracy picks: largest complexity", 15, int(h.accuracy_complexity.max()))
    red = 1 - h.accuracy_loss / h.best_loss  # the default-rule pick is the rational row in A-C
    check("accuracy pick: smallest loss reduction vs the rational form (paper: 3%)", 0.03, float(red.min()), tol=0.004)
    check("accuracy pick: largest loss reduction vs the rational form (paper: 13%)", 0.13, float(red.max()), tol=0.004)
    check("default rule picks in the rational family (A-C, of 30)", 30, int(h.best_class.isin(FAMILY).sum()))
    d = pd.read_csv(R + "pysr_rules_vs_mlp.csv")
    for c in "ABC":
        xm, s = COND[c]
        s_ = sub(d, c)
        if c in "AB":
            check(f"median D_KL of score picks, {c}", {"A": 130.0, "B": 225.8}[c], 100 * s_.pysr_score_interp.median() / (2 * s**2), rel=0.01)
        check(f"median D_KL of default picks, {c}", {"A": 0.50, "B": 0.55, "C": 0.44}[c], 100 * s_.pysr_best_interp.median() / (2 * s**2), tol=0.006)


@section("Section 5.2: why the score rule prefers a line (Table 3 and expected losses)")
def s_why():
    exp = {"A": (0.199, 0.9717), "B": (0.600, 0.9085), "C": (1.398, 0.7336)}
    for c, (xm, s) in COND.items():
        var, ident, lin, a = line_stats(xm)
        L1, L3, L5 = min(var, ident) + s * s, lin + s * s, s * s
        check(f"ratio L3^2/(L1 L5), {c}", exp[c][0], L3**2 / (L1 * L5), tol=0.002)
        check(f"variance explained by the best line, {c}", exp[c][1], 1 - lin / var, tol=0.0006)
    rows = pd.read_csv(R + "hof_rows_500.csv")
    hs = pd.read_csv(R + "hof_summary_500.csv")
    paper = {"line score": (1.44, 1.12, 0.58), "rational score": (0.70, 0.91, 0.79),
             "L1/L3": (17.7, 9.5, 3.2), "L3/L5": (4.0, 6.2, 4.9), "rational>line": (0, 0, 10)}
    for i, c in enumerate("ABC"):
        g = sub(rows, c)
        ls, rs, a, b, wins = [], [], [], [], 0
        for rep, gr in g.groupby("replicate"):
            gr = gr.set_index("complexity")
            fam = gr[gr.taxonomy_name.isin(FAMILY)]
            c5 = 5 if 5 in fam.index else int(fam.index.min())
            ls.append(float(gr.loc[3, "score"]))
            rs.append(float(gr.loc[c5, "score"]))
            a.append(float(gr.loc[1, "loss"] / gr.loc[3, "loss"]))
            b.append(float(gr.loc[3, "loss"] / gr.loc[c5, "loss"]))
            wins += int(gr.loc[c5, "score"] > gr.loc[3, "score"])
        check(f"median score of the line, {c}", paper["line score"][i], float(np.median(ls)), tol=0.011)
        check(f"median score of the rational form, {c}", paper["rational score"][i], float(np.median(rs)), tol=0.011)
        check(f"median L1/L3, {c}", paper["L1/L3"][i], float(np.median(a)), rel=0.012)
        check(f"median L3/L5, {c}", paper["L3/L5"][i], float(np.median(b)), rel=0.012)
        check(f"replicates with rational score > line score, {c}", paper["rational>line"][i], wins)
        s2 = COND[c][1] ** 2
        g2 = sub(hs, c)
        check(f"median training MSE/sigma^2, score pick, {c}", (3.55, 5.46, 0.94)[i], float((g2.score_loss / s2).median()), tol=0.006)
        check(f"median training MSE/sigma^2, default pick, {c}", 0.94, float((g2.best_loss / s2).median()), tol=0.006)


@section("Section 5.3: oracle baseline and its agreement with the analytic curve")
def s_oracle():
    m = pd.read_csv(R + "oracle_montecarlo_summary.csv")
    for i, c in enumerate("ABC"):
        row = sub(m, c).iloc[0]
        check(f"oracle MC P(rational | BIC), {c}", [0.964, 0.985, 0.994][i], row.P_rational_by_BIC, tol=0.0006)
        check(f"oracle MC P(rational | AIC), {c}", [0.855, 0.956, 0.987][i], row.P_rational_by_AIC, tol=0.0006)
        check(f"oracle SD of b-hat, {c}", [0.0063, 0.0101, 0.0223][i], row.b_hat_sd, tol=0.00006)
        check(f"oracle P(exact within 1%), {c}", [0.881, 0.670, 0.354][i], row.P_exact_within_1pct, tol=0.0006)
    o = pd.read_csv(R + "oracle_main_datasets.csv")
    check("BIC picks the rational family on the 30 datasets", 30, int(o.bic_pick.isin(["rational1", "rational2"]).sum()))
    check("AIC picks the rational family on the 30 datasets", 28, int(o.aic_pick.isin(["rational1", "rational2"]).sum()))
    oc = pd.read_csv(R + "sweep_oracle_curve.csv")
    oc = oc[np.isclose(oc.x_max, 0.5)]
    pred = {round(float(s), 3): norm.cdf(np.sqrt(dkl_line(0.5, s) / 2)) for s in oc.sigma}
    dev = max(abs(pred[round(float(s), 3)] - p) for s, p in zip(oc.sigma, oc.P_rational_BIC))
    check("max |oracle MC - Phi(sqrt(D_L/2))| (paper: within 0.07; largest gap 0.065)", 0.065, dev, tol=0.004)
    for s, p_obs, p_pred in [(0.05, 0.943, 0.945), (0.2, 0.657, 0.656)]:
        row = oc[np.isclose(oc.sigma, s)].iloc[0]
        check(f"oracle MC at sigma={s}", p_obs, row.P_rational_BIC, tol=0.0006)
        check(f"analytic prediction at sigma={s}", p_pred, pred[round(s, 3)], tol=0.0006)
    check("oracle P(line) at sigma = 0.02, 0.05, 0.1, 0.2, 0.4", "0.000,0.033,0.267,0.327,0.420",
          ",".join(f"{float(oc[np.isclose(oc.sigma, s)].P_linear_BIC.iloc[0]):.3f}" for s in (0.02, 0.05, 0.1, 0.2, 0.4)))
    check("D_Q below 0.05 for every sigma >= 0.05 (X_max=0.5)", True,
          all(dkl_quad(0.5, s) < 0.05 for s in (0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)))


@section("Section 5.4: exact recovery and estimator variability")
def s_exact():
    h = pd.read_csv(R + "hof_summary_500.csv")
    o = pd.read_csv(R + "oracle_main_datasets.csv")
    j = o.merge(h[["condition", "replicate", "best_class", "best_expr"]], on=["condition", "replicate"])
    agree = int(((j.exact_1pct.astype(bool)) == (j.best_class == "Exact Symbolic")).sum())
    check("PySR (default rule) and least squares agree on the exact criterion (of 30)", 30, agree)
    check("datasets meeting the criterion for both (9+5+4)", 18,
          int(((j.exact_1pct.astype(bool)) & (j.best_class == "Exact Symbolic")).sum()))
    for c, n in zip("ABC", (9, 5, 4)):
        check(f"PySR (default rule) Exact Symbolic, {c}", n, int((sub(h, c).best_class == "Exact Symbolic").sum()))
    if "b_hat" in o.columns:
        b_py = np.array([1.0 / val(e, 1.0) - 1.0 for e in j.best_expr])
        check("largest |b_PySR - b_least squares| over the 30 datasets (paper: 1.8e-5)", 1.8e-5,
              float(np.max(np.abs(b_py - j.b_hat.to_numpy()))), tol=0.3e-5)
    d = pd.read_csv(R + "sweep_summary.csv")
    g = d[np.isclose(d.x_max, 0.5) & np.isclose(d.sigma, 0.02)]
    check("sigma=0.02: PySR exact count", 11, int((g.best_class == "Exact Symbolic").sum()))
    check("sigma=0.02: least-squares exact count", 11, int(g.oracle_exact.astype(bool).sum()))
    check("sigma=0.02: same replicates (of 20)", 20,
          int(((g.best_class == "Exact Symbolic") == g.oracle_exact.astype(bool)).sum()))
    b = np.array([1.0 / val(e, 1.0) - 1.0 for e in sub(h, "C").score_expr])
    check("C: b min", 0.936, b.min(), tol=0.0006)
    check("C: b max", 1.033, b.max(), tol=0.0006)
    check("C: b mean", 0.9961, b.mean(), tol=0.00006)
    check("C: b median", 1.0002, np.median(b), tol=0.00006)
    check("C: mean |b-1|", 0.0210, np.abs(b - 1).mean(), tol=0.00006)
    check("C: median |b-1|", 0.0204, np.median(np.abs(b - 1)), tol=0.00006)


@section("Section 5.5: prediction and extrapolation (needs final_results.csv)")
def s_pred():
    fr = pd.read_csv(R + "final_results.csv")
    mlp, py = fr[fr.model == "MLP"], fr[fr.model == "PySR"]
    for c, i_, e_, t_ in [("A", 5.13e-6, 0.0334, 0.85), ("B", 6.96e-5, 0.0647, 0.82), ("C", 8.18e-3, 0.119, 0.28)]:
        m = sub(mlp, c)
        check(f"fixed MLP median interpolation, {c}", i_, m.interpolation_mse.median(), rel=0.01)
        check(f"fixed MLP median extrapolation, {c}", e_, m.extrapolation_mse.median(), rel=0.01)
        check(f"fixed MLP median training MSE/sigma^2, {c}", t_, float((m.training_mse / COND[c][1] ** 2).median()), tol=0.006)
    for c, i_, e_ in [("A", 2.60e-4, 0.501), ("B", 1.81e-3, 1.83), ("C", 2.18e-5, 5.83e-6)]:
        p = sub(py, c)
        check(f"PySR score median interpolation, {c}", i_, p.interpolation_mse.median(), rel=0.01)
        check(f"PySR score median extrapolation, {c}", e_, p.extrapolation_mse.median(), rel=0.01)
    for c, w in zip("ABC", (0, 0, 10)):
        a = sub(py, c).sort_values("replicate")
        b = sub(mlp, c).sort_values("replicate")
        check(f"original protocol wins (PySR lower interpolation), {c}", w,
              int((a.interpolation_mse.to_numpy() < b.interpolation_mse.to_numpy()).sum()))
        check(f"original protocol wins (PySR lower extrapolation), {c}", w,
              int((a.extrapolation_mse.to_numpy() < b.extrapolation_mse.to_numpy()).sum()))
    for c in "AB":
        s2 = COND[c][1] ** 2
        p = sub(py, c)
        check(f"score-rule line: interpolation error / sigma^2, {c}", {"A": 2.6, "B": 4.5}[c], p.interpolation_mse.median() / s2, tol=0.06)
        check(f"score-rule line: extrapolation error / sigma^2 (x1e3), {c}", {"A": 5.0, "B": 4.6}[c], p.extrapolation_mse.median() / s2 / 1e3, tol=0.06)
    d = pd.read_csv(R + "pysr_rules_vs_mlp.csv")
    cv = pd.read_csv(R + "mlp_cv_refit_final.csv")
    check("CV refits converged", 30, int(cv.converged.sum()))
    mc = cv.groupby(cv.condition.map(letter)).median(numeric_only=True)
    for c, t_, i_, e_ in [("A", 0.90, 3.70e-6, 2.09e-2), ("B", 0.90, 1.54e-5, 1.83e-2), ("C", 0.91, 9.96e-5, 1.48e-2)]:
        check(f"CV MLP median training MSE/sigma^2, {c}", t_, mc.loc[c, "train_mse_over_sigma2"], tol=0.006)
        check(f"CV MLP median interpolation, {c}", i_, mc.loc[c, "interpolation_mse"], rel=0.012)
        check(f"CV MLP median extrapolation, {c}", e_, mc.loc[c, "extrapolation_mse"], rel=0.012)
    al = cv.alpha.round(6).value_counts().to_dict()
    for a_, n in {0.1: 23, 0.01: 5, 1.0: 1, 0.001: 1}.items():
        check(f"CV-chosen alpha = {a_}", n, int(al.get(a_, 0)))
    med = d.groupby(d.condition.map(letter)).median(numeric_only=True)
    for col, vals in {"pysr_best_interp": (1.01e-6, 4.42e-6, 2.18e-5), "pysr_best_extrap": (2.18e-6, 3.31e-6, 5.83e-6)}.items():
        for c, v in zip("ABC", vals):
            check(f"median {col}, {c}", v, med.loc[c, col], rel=0.012)
    tests = []
    for c, g in d.groupby(d.condition.map(letter)):
        for m_ in ("interp", "extrap"):
            x, y = g[f"pysr_best_{m_}"].to_numpy(), g[f"mlp_cv_alpha_{m_}"].to_numpy()
            tests.append((c, m_, float(np.median(x / y)), int((x < y).sum()), float(wilcoxon(x, y, method="exact").pvalue)))
    p = np.array([t[4] for t in tests])
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for rk, i in enumerate(order):
        run = max(run, (len(p) - rk) * p[i])
        adj[i] = min(1.0, run)
    exp_ratio = {("A", "interp"): 0.24, ("B", "interp"): 0.36, ("C", "interp"): 0.32,
                 ("A", "extrap"): 1.3e-4, ("B", "extrap"): 2.8e-4, ("C", "extrap"): 4.7e-4}
    for (c, m_, ratio, wins, pv), ad in zip(tests, adj):
        check(f"median paired ratio PySR/MLP-CV, {c} {m_}", exp_ratio[(c, m_)], ratio, rel=0.03)
        check(f"wins (of 10), {c} {m_}", 10, wins)
        check(f"exact p, {c} {m_}", 0.00195, pv, tol=1e-5)
        check(f"Holm-adjusted p (6 tests), {c} {m_}", 0.0117, ad, tol=0.00005)


@section("Section 5.6: noise sweep")
def s_sweep():
    d = pd.read_csv(R + "sweep_summary.csv")
    d = d[np.isclose(d.x_max, 0.5)]
    exp = {0.02: dict(hof=20, best=20, oracle=20, obs=0), 0.05: dict(hof=13, best=0, oracle=20, obs=8),
           0.1: dict(hof=9, best=0, oracle=17, obs=19), 0.2: dict(hof=4, best=0, oracle=15, obs=18),
           0.4: dict(hof=1, best=0, oracle=14, obs=6)}
    for s, e in exp.items():
        g = d[np.isclose(d.sigma, s)]
        check(f"sigma={s}: runs", 20, len(g))
        check(f"sigma={s}: in hall of fame", e["hof"], int(g.rational_in_hof.sum()))
        check(f"sigma={s}: score picks in family", 0, int(g.score_class.isin(FAMILY).sum()))
        check(f"sigma={s}: default picks in family", e["best"], int(g.best_class.isin(FAMILY).sum()))
        check(f"sigma={s}: oracle (BIC) rational", e["oracle"], int(g.oracle_bic.isin(["rational1", "rational2"]).sum()))
        check(f"sigma={s}: default picks Observational", e["obs"], int((g.best_class == "Observational").sum()))
        check(f"sigma={s}: D_L", {0.02: 32.0, 0.05: 5.13, 0.1: 1.28, 0.2: 0.320, 0.4: 0.080}[s], dkl_line(0.5, s), rel=0.01)
    check("default rule in family over the 80 runs at sigma >= 0.05", 0, int(d[d.sigma >= 0.05].best_class.isin(FAMILY).sum()))
    check("score rule in family over all 100 runs", 0, int(d.score_class.isin(FAMILY).sum()))
    check("sigma=0.4: default picks that are Structural Failure", 14, int((d[np.isclose(d.sigma, 0.4)].best_class == "Structural Failure").sum()))
    check("likelihood-ratio prediction at sigma=0.05", 0.945, float(norm.cdf(np.sqrt(dkl_line(0.5, 0.05) / 2))), tol=0.0006)
    sr = pd.read_csv(R + "sweep_rules.csv").sort_values("sigma")
    check("bic-hof counts", "14,10,4,2,0", ",".join(str(int(v)) for v in sr["bic_hof"]))
    for col, e in {"best_f1.1": "17,8,2,0,0", "best_f1.25": "20,4,0,0,0", "best_f1.5": "20,0,0,0,0",
                   "best_f2": "6,0,0,0,0", "best_f3": "0,0,0,0,0"}.items():
        check(f"threshold counts {col}", e, ",".join(str(int(v)) for v in sr[col]))
    h = pd.read_csv(R + "sweep_hof_rows.csv")
    h = h[np.isclose(h.x_max, 0.5)]
    g0 = h[np.isclose(h.sigma, 0.05) & (h.replicate == 0)]
    line = float(g0[g0.complexity == 3].loss.iloc[0])
    lmin = float(g0.loss.min())
    fam = g0[g0.taxonomy_name.isin(FAMILY)]
    check("sigma=0.05 rep 0: line loss", 2.89e-3, line, rel=0.004)
    check("sigma=0.05 rep 0: lowest loss", 2.45e-3, lmin, rel=0.004)
    check("sigma=0.05 rep 0: ratio", 1.18, line / lmin, tol=0.005)
    check("sigma=0.05 rep 0: rational improves the line's loss by (%)", 14.0, 100 * (line - float(fam.loss.iloc[0])) / line, tol=0.3)
    check("sigma=0.05 rep 0: score of the line", 0.49, float(g0[g0.complexity == 3].score.iloc[0]), tol=0.006)
    check("sigma=0.05 rep 0: score of x/(x+b)", 0.08, float(fam.score.iloc[0]), tol=0.006)
    g2 = h[np.isclose(h.sigma, 0.02)]
    lines = [float(gr[gr.complexity == 3].loss.iloc[0]) / 4e-4 for _, gr in g2.groupby("replicate")]
    d2 = d[np.isclose(d.sigma, 0.02)]
    lowest = float((d2.min_loss / d2.noise_variance).median())
    check("sigma=0.02: median line loss / sigma^2", 1.59, float(np.median(lines)), tol=0.011)
    check("sigma=0.02: median lowest loss / sigma^2", 0.87, lowest, tol=0.006)
    check("sigma=0.02: their ratio (paper: tau >~ 1.8)", 1.8, float(np.median(lines)) / lowest, tol=0.06)


@section("Section 5.6 (continued): displacement test (needs sweep_hof_rows.csv and the data generator)")
def s_disp():
    sys.path.insert(0, ".")
    from oracle_baseline import fit_rational1
    from src.datasets import generate_dataset
    h = pd.read_csv(R + "sweep_hof_rows.csv")
    h = h[np.isclose(h.x_max, 0.5)]
    absent, c5class, gaps = {}, {}, []
    for (s, rep), g in h.groupby(["sigma", "replicate"]):
        if g.taxonomy_name.isin(FAMILY).any():
            continue
        X, Y = generate_dataset(100, 0.5, float(s), 1000 + int(rep), 2000 + int(rep))
        rss, _, _ = fit_rational1(X.ravel(), Y)
        lr = rss / 100
        small = g[g.complexity <= 5]
        gaps.append(100 * (lr - float(small.loss.min())) / lr)  # % by which the best-fitting x/(x+b) is worse
        key = round(float(s), 4)
        absent.setdefault(key, []).append(rep)
        row5 = g[g.complexity == 5]
        cl = row5.taxonomy_name.iloc[0] if len(row5) else "(none)"
        c5class[(key, cl)] = c5class.get((key, cl), 0) + 1
    for s, n in {0.05: 7, 0.1: 11, 0.2: 16, 0.4: 19}.items():
        check(f"sigma={s}: runs lacking a rational-family expression", n, len(absent.get(s, [])))
    gaps = np.array(gaps)
    check("absent runs (total)", 53, len(gaps))
    check("absent runs in which a <=5-node expression fits at least as well as x/(x+b)", 53, int((gaps >= -1e-4).sum()))
    check("median amount by which x/(x+b) is worse (%)", 1.3, float(np.median(gaps)), tol=0.06)
    check("largest amount by which x/(x+b) is worse (%)", 3.2, float(gaps.max()), tol=0.06)
    check("near-ties (gap below 0.01%)", 2, int((gaps < 1e-2).sum()))
    obs = sum(v for (s, cl), v in c5class.items() if cl == "Observational")
    sf = sum(v for (s, cl), v in c5class.items() if cl == "Structural Failure")
    check("complexity-5 slot Observational (of 53)", 48, obs)
    check("complexity-5 slot Structural Failure (of 53)", 5, sf)


@section("Section 4.5 and Appendix A: MLP rerun, pilot, calibration")
def s_calib():
    a = pd.read_csv(R + "main_results.csv")
    a = a[a.model == "MLP"].set_index(["condition", "replicate"]).sort_index()
    b = pd.read_csv(R + "mlp_results_v2.csv").set_index(["condition", "replicate"]).sort_index()
    ch = (np.abs(a.training_mse - b.training_mse) > 1e-9 * np.maximum(1.0, np.abs(a.training_mse))).groupby(level=0).sum()
    check("fits changed by the rerun: A, B, C", "1,1,7", ",".join(str(int(ch[k])) for k in sorted(ch.index, key=letter)))
    check("fits changed by the rerun (total)", 9, int(ch.sum()))
    conds = list(a.index.get_level_values(0).unique())
    for c in "AB":
        k = [x for x in conds if x.startswith(f"Condition {c}")][0]
        check(f"median training MSE unchanged by the rerun, {c}", True, bool(abs(a.loc[k].training_mse.median() - b.loc[k].training_mse.median()) < 1e-12))
    kC = [x for x in conds if x.startswith("Condition C")][0]
    check("C: median training MSE/sigma^2 in the first run", 0.46, float(a.loc[kC].training_mse.median() / 0.0025), tol=0.006)
    check("C: median training MSE/sigma^2 after the rerun", 0.28, float(b.loc[kC].training_mse.median() / 0.0025), tol=0.006)
    p = pd.read_csv(R + "pilot_results.csv")
    h = pd.read_csv(R + "hof_summary_500.csv")
    for c in "ABC":
        pe = sub(p, c).expression.iloc[0]
        g = sub(h, c)
        me = g[g.replicate == 0].score_expr.iloc[0]
        check(f"pilot (5000 iterations) expression equals main replicate 0 as a function, {c}", True, same_function(pe, me))
    bc = pd.read_csv(R + "budget_calibration.csv")
    for c, (a_, b_) in {"A": (2.2, 22.4), "B": (2.5, 24.5), "C": (2.5, 20.4)}.items():
        g = bc[bc.condition == f"Condition {c}"].sort_values("niterations")
        check(f"budget run time at 500 and 5000 iterations (min), {c}", f"{a_},{b_}", f"{g.runtime_minutes.iloc[0]:.1f},{g.runtime_minutes.iloc[-1]:.1f}")
        check(f"selected expression identical at all budgets, {c}", True, bool(all(same_function(g.expression.iloc[0], e) for e in g.expression)))
    rb = pd.read_csv(R + "robustness_calibration.csv", skipinitialspace=True)
    rb.columns = [c.strip() for c in rb.columns]  # the saved header has leading spaces
    worst = 0.0
    for (c, sx), g in rb.groupby(["condition", "dataset_seed_x"]):
        vals = [val(e, 1.0) for e in g.expression]
        worst = max(worst, abs(vals[0] - vals[1]) / abs(vals[0]))
    check("robustness: the two PySR seeds agree to at least 4 significant digits (max relative difference < 1e-4)", True, worst < 1e-4)
    check("robustness: runs", 18, len(rb))

@section("IEEE manuscript: additional checks")
def s_ieee():
    s2 = {c: COND[c][1] ** 2 for c in COND}
    h = pd.read_csv(R + "hof_rows_500.csv")
    h["c"] = h.condition.str.extract(r"Condition (\w)")[0]
    f5 = h[(h.complexity == 5) & h.taxonomy_name.isin(FAMILY)]
    r = f5.loss / f5.c.map(s2)
    check("law family at complexity 5 in every main run", 30, int(f5.groupby(["c", "replicate"]).ngroups))
    check("complexity-5 law loss / sigma^2, smallest", 0.66, r.min(), tol=0.005)
    check("complexity-5 law loss / sigma^2, largest", 1.18, r.max(), tol=0.005)
    s = pd.read_csv(R + "sweep_hof_rows.csv")
    lines, mins, present_line, present = {}, {}, 0, 0
    for (sig, rep), g in s.groupby(["sigma", "replicate"]):
        lines.setdefault(sig, []).append(g[g.complexity == 3].loss.min() / sig ** 2)
        mins.setdefault(sig, []).append(g.loss.min() / sig ** 2)
        if sig >= 0.05 and g.taxonomy_name.isin(FAMILY).any():
            present += 1
            ok = g[g.loss <= 1.5 * g.loss.min()]
            present_line += int(ok.loc[ok.score.idxmax()].complexity == 3)
    check("median line loss / sigma^2 at sigma=0.05", 1.06, float(np.median(lines[0.05])), tol=0.005)
    check("median lowest loss / sigma^2 at sigma=0.05", 0.89, float(np.median(mins[0.05])), tol=0.005)
    check("runs at sigma>=0.05 with the law present", 27, present)
    check("of those, default rule returns the line (complexity 3)", 25, present_line)
    xs = np.linspace(1e-6, 0.5, 20001)
    n_fail, n_pole = 0, 0
    for rep, g in s[np.isclose(s.sigma, 0.4)].groupby("replicate"):
        ok = g[g.loss <= 1.5 * g.loss.min()]
        p = ok.loc[ok.score.idxmax()]
        if p.taxonomy_name != "Structural Failure":
            continue
        n_fail += 1
        den = sp.fraction(sp.cancel(sp.together(sp.sympify(p.equation, locals={"x0": X0}))))[1]
        v = np.broadcast_to(np.asarray(sp.lambdify(X0, den, "numpy")(xs), float), xs.shape)
        n_pole += int(np.any(np.sign(v[:-1]) != np.sign(v[1:])))
    check("sigma=0.4: default-rule Structural Failures", 14, n_fail)
    check("sigma=0.4: of those, with a pole inside [0, 0.5]", 13, n_pole)
    m = pd.read_csv(R + "hof_summary_500.csv")
    rb = pd.read_csv(R + "robustness_calibration.csv", skipinitialspace=True)
    rb.columns = [c.strip() for c in rb.columns]
    bc = pd.read_csv(R + "budget_calibration.csv")
    n_main = int(m[m.condition.str.startswith("Condition C")].score_class.isin(FAMILY).sum())
    n_rob = int(rb[rb.condition == "Condition C"].groupby("dataset_seed_x").taxonomy_name.first().isin(FAMILY).sum())
    n_cal = int(bc[bc.condition == "Condition C"].taxonomy_name.iloc[0] in FAMILY)
    check("score rule returns the law on distinct Condition C datasets (of 14)", 13, n_main + n_rob + n_cal)
    oc = pd.read_csv(R + "sweep_oracle_curve.csv")
    check("oracle MC P(law) at sigma=0.4", 0.57, float(oc[np.isclose(oc.sigma, 0.4)].P_rational_BIC.iloc[0]), tol=0.005)

@section("Noise-aware rules (Table: noise-aware rules, Section V-F)")
def s_noise_aware():
    sm = pd.read_csv(R + "noise_aware_selection_summary.csv")
    pr = pd.read_csv(R + "noise_aware_selection_perrun.csv")
    rules = ["law_in_hof", "best", "bic_hof", "nf_known", "bic_known", "nf_est"]
    paper = {  # rows of the new table: in hall of fame, default, bic-hof, NF known, BIC known, NF estimated
        ("x/(1+x) main", None): (30, 30, 24, 30, 24, 30),
        ("x/(1+x) sweep", "sigma=0.02"): (20, 20, 14, 20, 14, 20),
        ("x/(1+x) sweep", "sigma=0.05"): (13, 0, 10, 1, 10, 1),
        ("x/(1+x) sweep", "sigma=0.1"): (9, 0, 4, 0, 5, 0),
        ("x/(1+x) sweep", "sigma=0.2"): (4, 0, 2, 0, 2, 0),
        ("x/(1+x) sweep", "sigma=0.4"): (1, 0, 0, 0, 0, 0),
        ("hill2", None): (30, 30, 25, 29, 25, 30),
        ("velocity", None): (29, 26, 18, 27, 18, 27),
    }
    for (s_, c_), vals in paper.items():
        g = sm[sm["set"] == s_] if c_ is None else sm[(sm["set"] == s_) & (sm["condition"] == c_)]
        for r_, v in zip(rules, vals):
            check(f"{s_} {c_ or 'all'}: {r_}", v, int(g[r_].sum()))
    s05 = pr[(pr["set"] == "x/(1+x) sweep") & (pr["condition"] == "sigma=0.05") & pr["law_in_hof"]]
    check("sigma=0.05, law present: noise-floor rule picks the line (complexity 3)", 12,
          int((s05["nf_known_complexity"] == 3).sum()))
    low = pr[(pr["set"] == "x/(1+x) main") | ((pr["set"] == "x/(1+x) sweep") & (pr["condition"] == "sigma=0.02"))]
    miss = low[~low["bic_known_law"]]["bic_known_complexity"]
    check("BIC (sigma known) misses at low noise: smallest complexity chosen", 9, int(miss.min()))
    check("BIC (sigma known) misses at low noise: largest complexity chosen", 15, int(miss.max()))
    check("noise-floor rule misses the law where the default rule finds it", 1,
          int((pr["best_law"] & ~pr["nf_known_law"]).sum()))
    check("noise-floor rule finds the law where the default rule misses it", 2,
          int((~pr["best_law"] & pr["nf_known_law"]).sum()))
    d = (sm["nf_known"] - sm["nf_est"]).abs().max()
    check("largest per-condition difference, noise floor sigma known vs estimated", 1, int(d))
    check("sigma_hat / sigma, smallest", 0.79, pr["sigma_hat_over_sigma"].min(), tol=0.005)
    check("sigma_hat / sigma, largest", 1.10, pr["sigma_hat_over_sigma"].max(), tol=0.005)
    m = sm[sm["set"] == "x/(1+x) main"]
    for c_ in "ABC":
        check(f"noise floor with sigma 20% too low, Condition {c_}", 2,
              int(m[m["condition"] == c_]["nf_known_x0.8"].iloc[0]))
        
n_pass = sum(1 for l in OUT if l.startswith("PASS"))
n_chk = sum(1 for l in OUT if l.startswith(("CHECK", "ERROR")))
n_skip = sum(1 for l in OUT if l.startswith("SKIPPED"))
summary = f"\nSUMMARY: {n_pass} PASS, {n_chk} CHECK/ERROR, {n_skip} SKIPPED"
print(summary)
OUT.append(summary)
os.makedirs(R, exist_ok=True)
with open(R + "verify_paper_numbers.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT))
