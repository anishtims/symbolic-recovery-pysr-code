"""
laws, analytic quantities, taxonomy and pre-registered predictions for the multi-law extension.

everything here is deterministic and needs no PySR. 
run
    python laws.py design            # table used to choose conditions (nothing is fitted)
    python laws.py predict hill2     # pre-registered predictions for the chosen conditions of one law
    python laws.py predict all       # same for all laws; writes results/predictions_<law>.csv

laws (all expressible with PySR operators {+,-,*,/}, same operator set and maxsize as the paper)
  mm        f(x) = x/(1+x)                  original law (kept only for cross-checks)
  hill2     f(x) = x^2/(1+x^2)              hill equation, cooperativity n=2 (sigmoidal binding)
  velocity  f(u) = (u-0.9)/(1-0.9u)         relativistic velocity transformation (c=1) to a frame moving at 0.9c

for each law the "competitor" is the simplest family that is expected to be stored in the hall of
fame at low complexity and to approximate the law on a short domain. It is DECLARED here, before any run:
  mm        a*x            (straight line through the origin)
  hill2     a*x^2          (pure power law through the origin)  -- REVISED after the pilot to a*x: PySR stores the line at complexity 3
  velocity  a + b*x        (affine)
"""

import argparse
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.stats import norm

X0 = sp.Symbol("x0")
KL_REFERENCE = 2 * norm.ppf(0.95) ** 2  # 5.411
EMIN_OVER_S2 = 0.87  # median (lowest loss)/sigma^2 measured in the original study (sigma=0.02 sweep runs)


@dataclass
class Law:
    name: str
    label: str
    f: callable
    sympy_expr: str
    comp_label: str
    comp_powers: tuple  # monomials of the competitor family
    complexities: tuple  # (row before competitor, competitor, law) -- ASSUMED hall-of-fame complexities
    template_num: tuple  # monomial degrees allowed in the numerator (family definition)
    template_den: tuple  # monomial degrees allowed in the denominator (includes 0)
    truth: dict  # normalised coefficients: numerator {deg: c}, denominator {deg: c} (den constant = 1)
    conditions: list = field(default_factory=list)  # (name, x_max, sigma) chosen BEFORE running
    sweep_xmax: float = 0.5
    note: str = ""
    hof_rows: tuple = None  # stylised hall of fame observed in the pilot: ((complexity, kind), ...)


LAWS = {
    "mm": Law(
        "mm", "x/(1+x)", lambda x: x / (1.0 + x), "x/(1+x)", "a*x", (1,), (1, 3, 5),
        (1,), (0, 1), {"num": {1: 1.0}, "den": {0: 1.0, 1: 1.0}},
        [("A", 0.5, 0.01), ("B", 1.0, 0.02), ("C", 2.0, 0.05)], 0.5, "original law"),
    "hill2": Law(
        "hill2", "x^2/(1+x^2)", lambda x: x**2 / (1.0 + x**2), "x**2/(1+x**2)", "a*x", (1,), (1, 3, 7),
        (2,), (0, 2), {"num": {2: 1.0}, "den": {0: 1.0, 2: 1.0}},
        [("A", 0.7, 0.01), ("B", 1.0, 0.02), ("C", 1.5, 0.02)], 0.7, "Hill equation, n=2",
        ((1, "base"), (3, ((1,),)), (5, ((2,), (0, 1))), (7, "law"))),
    "velocity": Law(
        "velocity", "(u-0.9)/(1-0.9u)", lambda x: (x - 0.9) / (1.0 - 0.9 * x), "(x-0.9)/(1-0.9*x)",
        "a+b*u", (0, 1), (1, 5, 7),
        (0, 1), (0, 1), {"num": {0: -0.9, 1: 1.0}, "den": {0: 1.0, 1: -0.9}},
        [("A", 0.7, 0.01), ("B", 0.7, 0.02), ("C", 0.85, 0.02)], 0.7,
        "relativistic velocity transformation, c=1, frame speed 0.9c (pole at u=1.11)"),
}


# analytic quantities
_GL_X, _GL_W = np.polynomial.legendre.leggauss(600)


def _grid(x_max):
    x = 0.5 * x_max * (_GL_X + 1.0)
    w = 0.5 * _GL_W  # weights for the MEAN over [0, x_max]
    return x, w


def competitor_projection(law, x_max):
    """least-squares projection of f onto the competitor family over [0, x_max] (uniform measure).
    
    returns (coefficients, MSE, variance explained)."""
    x, w = _grid(x_max)
    fx = law.f(x)
    B = np.stack([x**p for p in law.comp_powers], axis=1)
    G = B.T @ (B * w[:, None])
    r = B.T @ (fx * w)
    c = np.linalg.solve(G, r)
    res = fx - B @ c
    mse = float(np.sum(w * res**2))
    mu = float(np.sum(w * fx))
    var = float(np.sum(w * (fx - mu) ** 2))
    return c, mse, 1.0 - mse / var


def base_mse(law, x_max):
    """excess loss of the best single-node row: min(best constant, identity x)."""
    x, w = _grid(x_max)
    fx = law.f(x)
    mu = float(np.sum(w * fx))
    var = float(np.sum(w * (fx - mu) ** 2))
    ident = float(np.sum(w * (fx - x) ** 2))
    return min(var, ident)


def proj_mse(law, x_max, powers):
    """MSE (uniform measure on [0, x_max]) of the least-squares projection of f onto span{x^p}."""
    x, w = _grid(x_max)
    fx = law.f(x)
    B = np.stack([x**p for p in powers], axis=1)
    c = np.linalg.solve(B.T @ (B * w[:, None]), B.T @ (fx * w))
    return float(np.sum(w * (fx - B @ c) ** 2))


def d_kl(mse, sigma, n=100):
    return n * mse / (2.0 * sigma**2)


def predict(law, x_max, sigma, n=100):
    """pre-registered predictions for one condition (assumed hall-of-fame complexities in law.complexities)."""
    c0, cc, cl = law.complexities
    _, mse_c, r2 = competitor_projection(law, x_max)
    s2 = sigma**2
    L1, Lc, Ll = s2 + base_mse(law, x_max), s2 + mse_c, s2
    s_comp = np.log(L1 / Lc) / (cc - c0)
    s_law = np.log(Lc / Ll) / (cl - cc)
    D = d_kl(mse_c, sigma, n)
    tau_comp = Lc / (EMIN_OVER_S2 * s2)  # loss of the competitor in units of the expected lowest loss
    return {
        "law": law.name, "x_max": x_max, "sigma": sigma, "D_competitor": D, "var_explained": r2,
        "score_competitor": s_comp, "score_law": s_law,
        "pred_score_rule": "law" if s_law > s_comp else "competitor",
        "tau_competitor_enters": tau_comp,
        "pred_best_1.5": "competitor admitted (law likely missed)" if tau_comp <= 1.5 else "law returned",
        "oracle_LR_prediction": float(norm.cdf(np.sqrt(D / 2.0))),
    }


def predict_revised(law, x_max, sigma, tau=1.5):
    """pilot-informed prediction (hill2 only): the hall of fame observed in the pilot has the rows
    c1 constant, c3 line a*x, c5 a*x^2 or a+b*x, c7 the law. Expected losses: sigma^2 + projection error, law = sigma^2.

    returns the predicted score-rule pick (complexity) and the predicted default-rule pick."""
    if law.hof_rows is None:
        return None
    s2 = sigma**2
    rows = []
    for c, kind in law.hof_rows:
        if kind == "base":
            L = s2 + base_mse(law, x_max)
        elif kind == "law":
            L = s2
        else:
            L = s2 + min(proj_mse(law, x_max, p) for p in kind)
        rows.append((c, L))
    kept, prev = [], np.inf
    for c, L in rows:
        if L < prev:
            kept.append((c, L))
            prev = L
    scores = [0.0] + [np.log(kept[i - 1][1] / kept[i][1]) / (kept[i][0] - kept[i - 1][0]) for i in range(1, len(kept))]
    lmin = EMIN_OVER_S2 * s2
    best_s = max(range(len(kept)), key=lambda i: scores[i])
    adm = [i for i in range(len(kept)) if kept[i][1] <= tau * max(lmin, 1e-300) or kept[i][0] == law.complexities[2]]
    best_d = max(adm, key=lambda i: scores[i])
    law_c = law.complexities[2]
    return {"law": law.name, "x_max": x_max, "sigma": sigma,
            "row_losses_over_s2": {c: round(L / s2, 2) for c, L in kept},
            "row_scores": {kept[i][0]: round(scores[i], 2) for i in range(len(kept))},
            "pred_score_pick_complexity": kept[best_s][0],
            "pred_score_rule": "law" if kept[best_s][0] == law_c else f"simpler model (complexity {kept[best_s][0]})",
            "pred_default_pick_complexity": kept[best_d][0],
            "pred_default_rule": "law" if kept[best_d][0] == law_c else f"simpler model (complexity {kept[best_d][0]})"}


def sigma_at_reference(law, x_max, n=100):
    """sigma at which D_competitor equals the 5% reference level 5.411."""
    _, mse_c, _ = competitor_projection(law, x_max)
    return float(np.sqrt(n * mse_c / (2.0 * KL_REFERENCE)))


# taxonomy
def _poly_coeffs(expr, tol=1e-9):
    p = sp.Poly(sp.expand(expr), X0)
    out = {}
    for (deg,), c in p.terms():
        c = float(c)
        if abs(c) > tol:
            out[int(deg)] = c
    return out


def parse_family(expr_str):
    """return (num_coeffs, den_coeffs) normalised so that the denominator constant is 1, or None."""
    try:
        e = sp.sympify(str(expr_str), locals={"x0": X0, "x": X0})
        n, d = sp.fraction(sp.together(sp.nsimplify(e, rational=False)))
        num, den = _poly_coeffs(n), _poly_coeffs(d)
        if 0 not in den:
            return None
        s = den[0]
        return {k: v / s for k, v in num.items()}, {k: v / s for k, v in den.items()}
    except Exception:
        return None


def expected_divergence(law, expr_str, x_max, sigma, n=100):
    try:
        e = sp.sympify(str(expr_str), locals={"x0": X0, "x": X0})
        fn = sp.lambdify(X0, e, "numpy")
        x = np.linspace(1e-8, float(x_max), 5000)  # same dense deterministic grid as the original taxonomy code
        with np.errstate(all="ignore"):
            g = np.broadcast_to(np.asarray(fn(x), dtype=float), x.shape)
        if not np.all(np.isfinite(g)):
            return np.inf
        return d_kl(float(np.mean((law.f(x) - g) ** 2)), sigma, n)
    except Exception:
        return np.inf


def exact_from_coeffs(law, num, den):
    """True if every normalised coefficient is within 1% (relative) of the law's."""
    return all(abs(num[k] - law.truth["num"][k]) <= 0.01 * abs(law.truth["num"][k]) for k in num) and \
           all(abs(den[k] - law.truth["den"][k]) <= 0.01 * abs(law.truth["den"][k]) for k in den)


def classify(law, expr_str, x_max, sigma, n=100):
    """'Exact Symbolic' | 'Structural' | 'Observational' | 'Structural Failure' (same definitions as the paper)."""
    fam = parse_family(expr_str)
    if fam is not None:
        num, den = fam
        nd = {k for k in num}
        dd = {k for k in den}
        if nd == set(law.template_num) and dd == set(law.template_den):
            return "Exact Symbolic" if exact_from_coeffs(law, num, den) else "Structural"
    return "Observational" if expected_divergence(law, expr_str, x_max, sigma, n) <= KL_REFERENCE else "Structural Failure"


FAMILY = {"Exact Symbolic", "Structural"}


# CLI
def _design():
    print("Design table. D = divergence of the DECLARED competitor, R2 = variance of f it explains.")
    print("pred_score = which expression the score rule is predicted to return; tau = competitor loss / expected lowest loss.\n")
    for name in ("hill2", "velocity"):
        law = LAWS[name]
        print(f"--- {name}: f = {law.label}   competitor {law.comp_label}   assumed complexities {law.complexities}")
        print(f"{'x_max':>6} {'sigma':>7} {'D_comp':>9} {'R2':>7} {'s_comp':>7} {'s_law':>7} {'score rule':>11} {'tau':>6}")
        for xm in ((0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0) if name == "hill2" else (0.3, 0.5, 0.7, 0.85, 1.0)):
            if name == "velocity" and xm > 1.0:
                continue
            for s in (0.005, 0.01, 0.02, 0.05, 0.1):
                p = predict(law, xm, s)
                print(f"{xm:6.2f} {s:7.3f} {p['D_competitor']:9.2f} {p['var_explained']:7.3f} {p['score_competitor']:7.2f} "
                      f"{p['score_law']:7.2f} {p['pred_score_rule']:>11} {p['tau_competitor_enters']:6.2f}")
        print()


def _predict_revised(names):
    import pandas as pd
    os.makedirs("results", exist_ok=True)
    for name in names:
        law = LAWS[name]
        if law.hof_rows is None:
            print(f"\n{name}: no analytic score-rule prediction. the pilot showed a hall of fame dominated by polynomial rows "
                  "(affine, quadratic, cubic) of a different shape in each condition; the analysis reports what happened descriptively.")
            continue
        rows = []
        for cname, xm, s_ in law.conditions:
            p = predict_revised(law, xm, s_)
            p["condition"] = cname
            rows.append(p)
        df = pd.DataFrame(rows)
        path = f"results/predictions_{name}_revised.csv"
        df.to_csv(path, index=False)
        print(f"\n{name} REVISED (after the pilot; the original file results/predictions_{name}.csv is kept unchanged)")
        print(df.drop(columns=["law"]).to_string(index=False))
        print(f"saved {path}  -- archive it BEFORE the main runs")


def _predict(names):
    os.makedirs("results", exist_ok=True)
    import pandas as pd
    for name in names:
        law = LAWS[name]
        rows = []
        for cname, xm, s in law.conditions:
            p = predict(law, xm, s)
            p["condition"] = cname
            rows.append(p)
        df = pd.DataFrame(rows)
        path = f"results/predictions_{name}.csv"
        if os.path.exists(path):
            print(f"\n{path} already exists and is NOT overwritten (it is your on-record original prediction). "
                  f"Use 'python laws.py predict_revised {name}' for the revised one.")
            continue
        df.to_csv(path, index=False)
        print(f"\n{name}: f = {law.label}, competitor {law.comp_label}, sweep x_max = {law.sweep_xmax}")
        print(df.drop(columns=["law"]).round(4).to_string(index=False))
        print(f"sigma where D_competitor = 5.41 at the sweep domain: {sigma_at_reference(law, law.sweep_xmax):.4f}")
        print(f"(saved {path}; commit this file BEFORE running PySR so the predictions are on record)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["design", "predict", "predict_revised"])
    ap.add_argument("law", nargs="?", default="all")
    a = ap.parse_args()
    if a.cmd == "design":
        _design()
    elif a.cmd == "predict_revised":
        _predict_revised([k for k in LAWS if k != "mm"] if a.law == "all" else [a.law])
    else:
        _predict([k for k in LAWS if k != "mm"] if a.law == "all" else [a.law])