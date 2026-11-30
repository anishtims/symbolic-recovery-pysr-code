"""
expression equivalence and recovery taxonomy.
the taxonomy deliberately separates:
1. exact symbolic recovery
2. structural-family recovery
3. statistical/observational equivalence
4. predictive approximation
5. structural failure

the target physical law is: f(x) = x / (1 + x), and the target rational structural family is: A*x / (B*x + 1) after denominator normalization.
"""

import numpy as np
import sympy as sp
from scipy.stats import norm

from src.physical_law import f

"""
under the equal-prior simple-vs-simple Gaussian test:
     P_error = Phi(-sqrt(D_KL / 2))

setting P_error = 0.05 gives approximately D_KL = 5.41 (used below).
"""

# IMP: this is operational tolerance
EXACT_PARAM_TOL = 1e-2  # 1%
OBS_DKL_THRESHOLD = 5.411 # explicit value for easier audit and change in case the experimental decision criterion changes
PRED_MSE_FACTOR = 1.5 # methodological choice
STRUCTURAL_EPS = 1e-12 # numerical tolerance used only for structural algebra checks

def _relative_error(estimate, truth):
    estimate = float(estimate)
    truth = float(truth)

    if abs(truth) < STRUCTURAL_EPS:
        return abs(estimate - truth)

    return abs(estimate - truth) / abs(truth)


def _safe_float(value):
    try:
        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except (TypeError, ValueError):
        return None

def _parse_expression(expr_str):
    """
    convert a PySR expression string into a SymPy expression (PySR normally uses x0 as the input variable, while our
    internal symbolic variable is x.)
    """
    x = sp.Symbol("x", positive=True)

    try:
        expr = sp.sympify(
            expr_str,
            locals={
                "x0": x,
                "x": x,
            },
        )

        return x, expr

    except Exception:
        return x, None

def _extract_rational_parameters(expr, x):
    """
    determine whether an expression belongs to the target family A*x / (B*x + 1) after normalization of the denominator constant term.
    
    returns
        (A_normalized, B_normalized)
        if the expression belongs to the family.

        none, otherwise.
    """
    try:
        simplified = sp.cancel(expr)

        numerator, denominator = sp.fraction(
            simplified
        )

        # Numerator and denominator must both be linear.
        if sp.degree(numerator, x) != 1:
            return None

        if sp.degree(denominator, x) != 1:
            return None

        # Numerator must have zero intercept.
        if sp.simplify(
            numerator.subs(x, 0)
        ) != 0:
            return None

        # Denominator constant must be nonzero so we can
        # normalize it to one.
        denominator_constant = sp.simplify(
            denominator.subs(x, 0)
        )

        if sp.simplify(denominator_constant) == 0:
            return None

        numerator_poly = sp.Poly(
            numerator,
            x,
        )

        denominator_poly = sp.Poly(
            denominator,
            x,
        )

        numerator_x = numerator_poly.coeff_monomial(
            x
        )

        denominator_x = denominator_poly.coeff_monomial(
            x
        )

        A_normalized = sp.simplify(
            numerator_x / denominator_constant
        )

        B_normalized = sp.simplify(
            denominator_x / denominator_constant
        )

        A_float = _safe_float(A_normalized)
        B_float = _safe_float(B_normalized)

        if A_float is None or B_float is None:
            return None

        return A_float, B_float

    except Exception:
        return None

def _evaluate_expression(expr, x, x_values):
    try:
        func = sp.lambdify(
            x,
            expr,
            modules=["numpy"],
        )

        x_values = np.asarray(
            x_values,
            dtype=float,
        )

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
            under="ignore",
        ):
            y_pred = np.asarray(
                func(x_values),
                dtype=float,
            )

        if y_pred.shape != x_values.shape:
            return None

        if not np.all(
            np.isfinite(y_pred)
        ):
            return None

        return y_pred

    except Exception:
        return None

def functional_mse(
    expr_str,
    x_max,
    n_grid=5000,
):
    """
    compute noiseless functional MSE between the candidate and the true physical law over the uniform observed domain:
        X ~ U(0, x_max)
    this is:
        E[(h(X) - f(X))^2]
    approximated numerically by a dense deterministic grid.

    np.inf
        if expression evaluation fails.
    """
    x, expr = _parse_expression(
        expr_str
    )

    if expr is None:
        return np.inf

    if x_max <= 0:
        return np.inf

    x_values = np.linspace(
        1e-8,
        float(x_max),
        int(n_grid),
    )

    y_pred = _evaluate_expression(
        expr,
        x,
        x_values,
    )

    if y_pred is None:
        return np.inf

    y_true = f(
        x_values
    )

    return float(
        np.mean(
            (y_pred - y_true) ** 2
        )
    )

def candidate_expected_dkl(
    expr_str,
    x_max,
    sigma,
    N,
    n_grid=5000,
):
    """
    compute the population/expected KL divergence between the true law f and a candidate h under
        X ~ U(0, x_max)
        Y = f(X) + Normal(0, sigma^2)
    as
        D_KL(f || h)
          = N/(2*sigma^2)
            E[(f(X)-h(X))^2].

    it's the same statistical quantity used by the theoretical information layer of the project.

    returns np.inf for invalid inputs/evaluation failures.
    """
    if sigma <= 0:
        return np.inf

    if N <= 0:
        return np.inf

    mse = functional_mse(
        expr_str,
        x_max=x_max,
        n_grid=n_grid,
    )

    if not np.isfinite(mse):
        return np.inf

    return float(
        N
        * mse
        / (2.0 * sigma**2)
    )

def candidate_decision_error(
    candidate_dkl,
):
    """
    under the equal-prior simple-vs-simple Gaussian likelihood ratio test with threshold zero:
        P_error = Phi(-sqrt(D_KL / 2))
    
    returns np.nan for invalid KL values.
    """
    if candidate_dkl < 0:
        return np.nan

    if not np.isfinite(candidate_dkl):
        return 0.0

    return float(
        norm.cdf(
            -np.sqrt(
                candidate_dkl / 2.0
            )
        )
    )

def predictive_mse(
    expr_str,
    X,
    Y,
):
    """
    compute empirical predictive MSE between a candidate and observed data. 
    this is intentionally separate from noiseless functional MSE.
    """
    if X is None or Y is None:
        return np.inf

    x, expr = _parse_expression(
        expr_str
    )

    if expr is None:
        return np.inf

    try:
        x_values = np.asarray(
            X,
            dtype=float,
        ).reshape(-1)

        y_values = np.asarray(
            Y,
            dtype=float,
        ).reshape(-1)

        if x_values.shape != y_values.shape:
            return np.inf

        y_pred = _evaluate_expression(
            expr,
            x,
            x_values,
        )

        if y_pred is None:
            return np.inf

        return float(
            np.mean(
                (y_pred - y_values) ** 2
            )
        )

    except Exception:
        return np.inf

def surrogate_quality_ratio(
    expr_str,
    x_max,
    optimal_surrogate_mse,
    n_grid=5000,
):
    """
    compare the candidate's noiseless functional MSE with the theoretically optimal quadratic surrogate g*.
        R = MSE(candidate) / MSE(g*)

    Interpretation:
        R ~= 1
            candidate is close to the optimal surrogate.
        R >> 1
            candidate is substantially worse than the optimal quadratic explanation.
    this is meaningful only when the supplied optimal_surrogate_mse corresponds to the SAME x_max and sampling distribution.
    
    returns np.inf if the denominator is invalid.
    """
    if (
        optimal_surrogate_mse <= 0
        or not np.isfinite(
            optimal_surrogate_mse
        )
    ):
        return np.inf

    candidate_mse = functional_mse(
        expr_str,
        x_max=x_max,
        n_grid=n_grid,
    )

    if not np.isfinite(candidate_mse):
        return np.inf

    return float(
        candidate_mse
        / optimal_surrogate_mse
    )

# main taxonomy classifier
def classify_expression(
    expr_str,
    x_max,
    sigma,
    N=100,
    X=None,
    Y=None,
    X_eval=None,
    Y_eval=None,
    exact_param_tol=EXACT_PARAM_TOL,
    observational_dkl_threshold=OBS_DKL_THRESHOLD,
    predictive_mse_factor=PRED_MSE_FACTOR,
):
    """
    Classification:

    class 1: exact symbolic
    candidate belongs to the target rational family: A*x / (B*x + 1) and both normalized parameters are within the exact
    parameter tolerance of:
        A = 1
        B = 1.

    class 2: structural
    candidate belongs to the same rational family but one or more parameters fall outside the exact-recovery tolerance.

    class 3: observational
    candidate is NOT structurally rational, but its expected KL divergence relative to the true law is below the frozen
    statistical distinguishability threshold.

    class 4: predictive
    candidate is neither structurally recovered nor observationally indistinguishable, but it predicts HELD-OUT observations with
    MSE <= predictive_mse_factor * sigma^2; held-out data MUST be supplied via:
        X_eval
        Y_eval
    to avoid conflating training-set fit with generalization.

    class 5: structural failure
    none of the above
    """

    x, expr = _parse_expression(
        expr_str
    )

    if expr is None:
        return 5, "Structural Failure"

    rational_params = (
        _extract_rational_parameters(
            expr,
            x,
        )
    )

    if rational_params is not None:

        A_est, B_est = rational_params

        A_error = _relative_error(
            A_est,
            1.0,
        )

        B_error = _relative_error(
            B_est,
            1.0,
        )

        if (
            A_error <= exact_param_tol
            and
            B_error <= exact_param_tol
        ):
            return 1, "Exact Symbolic"

        return 2, "Structural"

    candidate_dkl = candidate_expected_dkl(
        expr_str,
        x_max=x_max,
        sigma=sigma,
        N=N,
    )

    if (
        np.isfinite(candidate_dkl)
        and
        candidate_dkl
        <= observational_dkl_threshold
    ):
        return 3, "Observational"

    if (
        X_eval is not None
        and
        Y_eval is not None
    ):

        eval_mse = predictive_mse(
            expr_str,
            X_eval,
            Y_eval,
        )

        predictive_threshold = (
            predictive_mse_factor
            * sigma**2
        )

        if (
            np.isfinite(eval_mse)
            and
            eval_mse <= predictive_threshold
        ):
            return 4, "Predictive"

    # --------------------------------------------------------
    # Class 5:
    # --------------------------------------------------------

    return 5, "Structural Failure"

def evaluate_expression(
    expr_str,
    x_max,
    sigma,
    N=100,
    optimal_surrogate_mse=None,
    X=None,
    Y=None,
    X_eval=None,
    Y_eval=None,
):
    """
    Return a dictionary of diagnostics for a candidate expression.

    This is useful for the main experiment because the taxonomy
    itself should not be the only recorded quantity.
    """

    taxonomy_class, taxonomy_name = (
        classify_expression(
            expr_str,
            x_max=x_max,
            sigma=sigma,
            N=N,
            X=X,
            Y=Y,
            X_eval=X_eval,
            Y_eval=Y_eval,
        )
    )

    candidate_mse = functional_mse(
        expr_str,
        x_max=x_max,
    )

    candidate_dkl = candidate_expected_dkl(
        expr_str,
        x_max=x_max,
        sigma=sigma,
        N=N,
    )

    candidate_error = (
        candidate_decision_error(
            candidate_dkl
        )
    )

    train_mse = predictive_mse(
        expr_str,
        X,
        Y,
    )

    eval_mse = predictive_mse(
        expr_str,
        X_eval,
        Y_eval,
    )

    surrogate_ratio = np.nan

    if (
        optimal_surrogate_mse is not None
    ):
        surrogate_ratio = (
            surrogate_quality_ratio(
                expr_str,
                x_max=x_max,
                optimal_surrogate_mse=(
                    optimal_surrogate_mse
                ),
            )
        )

    return {
        "taxonomy_class": taxonomy_class,
        "taxonomy_name": taxonomy_name,
        "functional_mse": candidate_mse,
        "candidate_dkl": candidate_dkl,
        "candidate_decision_error": candidate_error,
        "training_mse": train_mse,
        "evaluation_mse": eval_mse,
        "surrogate_quality_ratio": surrogate_ratio,
    }