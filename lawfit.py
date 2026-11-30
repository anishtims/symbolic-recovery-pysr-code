"""
least-squares fits, the oracle baseline, data generation and a stand-in for PySR (for dry runs).

data generation is identical to the paper's:  X ~ Uniform(0, x_max) from default_rng(seed_x),
Y = f(X) + N(0, sigma^2) from default_rng(seed_noise); dataset i uses seeds (1000+i, 2000+i), PySR seed 3000+i.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from laws import LAWS, exact_from_coeffs


def generate(law, N, x_max, sigma, seed_x, seed_noise):
    rng_x = np.random.default_rng(seed_x)
    rng_noise = np.random.default_rng(seed_noise)
    X = rng_x.uniform(0, x_max, size=(N, 1))
    Y = law.f(X.ravel()) + rng_noise.normal(0, sigma, size=N)
    return X, Y


def bic(rss, k, n):
    return n * np.log(rss / n) + k * np.log(n)


def _lin(x, y, powers):
    B = np.stack([x**p for p in powers], axis=1)
    c, *_ = np.linalg.lstsq(B, y, rcond=None)
    r = y - B @ c
    return float(r @ r), c


def _nls(fun, p0s, lo, hi, x, y):
    best = None
    for p0 in p0s:
        p0 = np.clip(np.asarray(p0, float), np.asarray(lo) + 1e-9, np.asarray(hi) - 1e-9)
        try:
            r = least_squares(lambda p: y - fun(x, p), p0, bounds=(lo, hi))
        except Exception:
            continue
        rss = float(r.fun @ r.fun)
        if best is None or rss < best[0]:
            best = (rss, r.x)
    if best is None:  # every start failed: return an infinitely bad fit instead of crashing
        best = (np.inf, np.asarray(p0s[0], float))
    return best


def _g(v):
    return f"{v:.8g}"


# models per law
# each fitter returns (rss, params, sympy-style string with variable x0)
def _hill2_models():
    def line(x, y):
        rss, c = _lin(x, y, (1,)); return rss, c, f"{_g(c[0])}*x0"

    def power2(x, y):
        rss, c = _lin(x, y, (2,)); return rss, c, f"{_g(c[0])}*x0**2"

    def quad0(x, y):
        rss, c = _lin(x, y, (1, 2)); return rss, c, f"{_g(c[0])}*x0 + {_g(c[1])}*x0**2"

    def affine(x, y):
        rss, c = _lin(x, y, (0, 1)); return rss, c, f"{_g(c[0])} + {_g(c[1])}*x0"

    def law1(x, y):
        rss, p = _nls(lambda x, p: x**2 / (x**2 + p[0]), [[0.1], [0.5], [1.0], [2.0], [5.0]], [1e-4], [1e3], x, y)
        return rss, p, f"x0**2/(x0**2 + {_g(p[0])})"

    def lawfree(x, y):
        rss, p = _nls(lambda x, p: p[0] * x**2 / (1 + p[1] * x**2),
                      [[1, 1], [0.5, 0.5], [2, 2], [1, 0.1], [0.3, 3]], [-1e3, 1e-6], [1e3, 1e3], x, y)
        return rss, p, f"{_g(p[0])}*x0**2/({_g(p[1])}*x0**2 + 1)"

    return [("line", 1, "competitor", line), ("power2", 1, "other", power2), ("affine", 2, "other", affine),
            ("quad0", 2, "other", quad0), ("law1", 1, "law", law1), ("lawfree", 2, "law", lawfree)]


def _velocity_models():
    def const(x, y):
        rss, c = _lin(x, y, (0,)); return rss, c, _g(c[0])

    def affine(x, y):
        rss, c = _lin(x, y, (0, 1)); return rss, c, f"{_g(c[0])} + {_g(c[1])}*x0"

    def quad(x, y):
        rss, c = _lin(x, y, (0, 1, 2)); return rss, c, f"{_g(c[0])} + {_g(c[1])}*x0 + {_g(c[2])}*x0**2"

    def law1(x, y):
        rss, p = _nls(lambda x, p: (x - p[0]) / (1 - p[0] * x), [[0.3], [0.6], [0.9], [0.95]], [0.0], [0.99], x, y)
        return rss, p, f"(x0 - {_g(p[0])})/(1 - {_g(p[0])}*x0)"

    def lawfree(x, y):
        xm = float(np.max(x))
        lo, hi = [-5, -5, -0.98 / xm], [5, 5, 50]
        Z = np.stack([np.ones_like(x), x, -x * y], axis=1)
        c0, *_ = np.linalg.lstsq(Z, y, rcond=None)
        starts = [c0, [-0.9, 1.0, -0.9], [-0.5, 1.0, -0.5], [-0.9, 1.0, 0.0], [0.0, 0.5, 0.1]]
        rss, p = _nls(lambda x, p: (p[0] + p[1] * x) / (1 + p[2] * x), starts, lo, hi, x, y)
        return rss, p, f"({_g(p[0])} + {_g(p[1])}*x0)/({_g(p[2])}*x0 + 1)"

    return [("const", 1, "other", const), ("affine", 2, "competitor", affine), ("quad", 3, "other", quad),
            ("law1", 1, "law", law1), ("lawfree", 3, "law", lawfree)]


MODELS = {"hill2": _hill2_models(), "velocity": _velocity_models()}


def law1_norm_coeffs(law, p):
    """normalised (denominator constant = 1) coefficients of the one-parameter law family."""
    if law.name == "hill2":
        return {2: 1.0 / p}, {0: 1.0, 2: 1.0 / p}
    if law.name == "velocity":
        return {0: -p, 1: 1.0}, {0: 1.0, 1: -p}
    raise ValueError(law.name)


def lawfree_norm_coeffs(law, p):
    """normalised coefficients of the free-coefficient law family (what PySR's expression can express)."""
    if law.name == "hill2":
        return {2: p[0]}, {0: 1.0, 2: p[1]}
    if law.name == "velocity":
        return {0: p[0], 1: p[1]}, {0: 1.0, 1: p[2]}
    raise ValueError(law.name)


def oracle_dataset(law, x, y):
    """fit the oracle pool; return dict with BIC picks (law family or not) and exactness of the law1 fit."""
    n = len(x)
    fits = {}
    for name, k, role, fitter in MODELS[law.name]:
        out = fitter(x, y)
        if out is None or out[0] is None:
            continue
        fits[name] = (out[0], k, role, out[1], out[2])
    b = {m: bic(v[0], v[1], n) for m, v in fits.items()}
    aic = {m: n * np.log(fits[m][0] / n) + 2 * fits[m][1] for m in fits}
    pick_b, pick_a = min(b, key=b.get), min(aic, key=aic.get)
    p1 = float(fits["law1"][3][0])
    num, den = law1_norm_coeffs(law, p1)
    numf, denf = lawfree_norm_coeffs(law, np.asarray(fits["lawfree"][3], float))
    return {
        "bic_pick": pick_b, "aic_pick": pick_a,
        "bic_law": fits[pick_b][2] == "law", "aic_law": fits[pick_a][2] == "law",
        "law1_param": p1, "law1_exact": bool(exact_from_coeffs(law, num, den)),
        "lawfree_exact": bool(exact_from_coeffs(law, numf, denf)),
        "law1_rss": fits["law1"][0], "comp_rss": min(v[0] for m, v in fits.items() if v[2] == "competitor"),
        "line_pick": fits[pick_b][2] == "competitor",
    }


def oracle_mc(law, x_max, sigma, n=100, reps=1000, seed0=10_000_000):
    rows = []
    for i in range(reps):
        X, Y = generate(law, n, x_max, sigma, seed0 + i, 2 * seed0 + i)
        rows.append(oracle_dataset(law, X.ravel(), Y))
    d = pd.DataFrame(rows)
    return {"n": reps, "P_law_BIC": float(d.bic_law.mean()), "P_law_AIC": float(d.aic_law.mean()),
            "P_competitor_BIC": float(d.line_pick.mean()), "P_exact_law1": float(d.law1_exact.mean()), "P_exact_lawfree": float(d.lawfree_exact.mean()),
            "law1_param_sd": float(d.law1_param.std())}


# stand-in for PySR (dry runs only)
def _law_row_expr(law, p):
    """expression of the one-parameter law in the form PySR stores it (hill2: x/(x+b/x), velocity: c1 + c2/(c3 - x))."""
    if law.name == "hill2":
        return f"x0/(x0 + {_g(p)}/x0)"
    v = p
    return f"{_g(-1 / v)} + {_g((1 / v - v) / v)}/({_g(1 / v)} - x0)"


def mock_hof(law, x, y, extra_rows=True):
    """build a hall-of-fame-like table from least-squares fits with the structure observed in the pilot
    (hill2: c1 constant, c3 line, c5 a*x^2 or affine, c7 law; velocity: c1 constant, c5 affine, c7 law).
    --> only exists so that the whole pipeline can be tested in seconds."""
    n = len(x)
    fits = {name: fitter(x, y) for name, k, role, fitter in MODELS[law.name]}
    mu = float(np.mean(y))
    cand = [(float(np.mean((y - mu) ** 2)), f"{_g(mu)}"), (float(np.mean((y - x) ** 2)), "x0")]
    c1 = min(cand, key=lambda t: t[0])
    rows = [(1, c1[0], c1[1])]
    if law.name == "hill2":
        rows.append((3, fits["line"][0] / n, fits["line"][2]))
        c5 = min([fits["power2"], fits["affine"]], key=lambda t: t[0])
        rows.append((5, c5[0] / n, c5[2]))
        law_c = 7
    else:
        rows.append((5, fits["affine"][0] / n, fits["affine"][2]))
        law_c = 7
    p = float(fits["law1"][1][0])
    rows.append((law_c, fits["law1"][0] / n, _law_row_expr(law, p)))
    if extra_rows:
        rows.append((law_c + 4, fits["law1"][0] / n * 0.99, _law_row_expr(law, p) + " + 0.000001*x0**3"))
    rows.sort(key=lambda t: t[0])
    keep, prev = [], np.inf
    for c, l, e in rows:  # PySR keeps only rows that improve on every simpler one
        if l < prev * (1 - 1e-12):
            keep.append((c, l, e))
            prev = l
    out, prevc, prevl = [], None, None
    for c, l, e in keep:
        sc = 0.0 if prevl is None else -np.log(l / prevl) / (c - prevc)
        out.append({"complexity": c, "loss": l, "score": sc, "equation": e, "sympy_format": e})
        prevc, prevl = c, l
    return pd.DataFrame(out)