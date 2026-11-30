import numpy as np

from src.equivalence import (
    OBS_DKL_THRESHOLD,
    candidate_decision_error,
    candidate_expected_dkl,
    classify_expression,
    evaluate_expression,
    functional_mse,
)

def test_exact_canonical_expression():
    code, name = classify_expression(
        "x0/(x0 + 1)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    assert code == 1
    assert name == "Exact Symbolic"


def test_exact_algebraic_equivalence():
    code, name = classify_expression(
        "2*x0/(2*x0 + 2)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    assert code == 1
    assert name == "Exact Symbolic"


def test_near_structural_recovery():
    code, name = classify_expression(
        "x0/(x0 + 0.96714824)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    assert code == 2
    assert name == "Structural"


def test_parameterically_close_structural_recovery():
    code, name = classify_expression(
        "1.003*x0/(1.001*x0 + 1)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    assert code == 1
    assert name == "Exact Symbolic"

def test_observational_equivalence_uses_dkl():
    """
    the candidate 0.8*x is deliberately evaluated with a large enough noise level that its expected KL divergence is below
    the 5% simple-vs-simple decision threshold.
    """

    candidate_dkl = candidate_expected_dkl(
        "0.8*x0",
        x_max=0.5,
        sigma=0.1,
        N=100,
    )

    assert candidate_dkl < OBS_DKL_THRESHOLD

    code, name = classify_expression(
        "0.8*x0",
        x_max=0.5,
        sigma=0.1,
        N=100,
    )

    assert code == 3
    assert name == "Observational"


def test_observational_candidate_has_nontrivial_decision_error():
    candidate_dkl = candidate_expected_dkl(
        "0.8*x0",
        x_max=0.5,
        sigma=0.1,
        N=100,
    )

    error_probability = candidate_decision_error(
        candidate_dkl
    )

    assert 0.05 < error_probability < 0.20

def test_predictive_requires_held_out_data():
    """
    a candidate that predicts held-out noisy observations well can be classified as Predictive only when X_eval and Y_eval
    are explicitly supplied.
    """

    rng = np.random.default_rng(123)

    sigma = 0.01

    X_eval = np.linspace(
        0.0,
        0.5,
        200,
    )

    Y_eval = (
        0.8 * X_eval
        + rng.normal(
            0.0,
            sigma,
            size=X_eval.shape,
        )
    )

    # without held-out data, this cannot be called predictive
    code_without_eval, name_without_eval = (
        classify_expression(
            "0.8*x0",
            x_max=0.5,
            sigma=sigma,
            N=100,
        )
    )

    assert code_without_eval == 5
    assert name_without_eval == "Structural Failure"

    # with held-out data, the predictive criterion can be applied
    code_with_eval, name_with_eval = (
        classify_expression(
            "0.8*x0",
            x_max=0.5,
            sigma=sigma,
            N=200,
            X_eval=X_eval,
            Y_eval=Y_eval,
        )
    )

    assert code_with_eval == 4
    assert name_with_eval == "Predictive"

def test_structural_failure():
    code, name = classify_expression(
        "x0**3 + 100",
        x_max=1.0,
        sigma=0.01,
        N=100,
    )

    assert code == 5
    assert name == "Structural Failure"


def test_constant_expression_fails():
    code, name = classify_expression(
        "100",
        x_max=1.0,
        sigma=0.01,
        N=100,
    )

    assert code == 5
    assert name == "Structural Failure"


def test_malformed_expression_fails():
    code, name = classify_expression(
        "this_is_not_a_valid_expression(",
        x_max=1.0,
        sigma=0.01,
        N=100,
    )

    assert code == 5
    assert name == "Structural Failure"

def test_functional_mse_is_nonnegative():
    mse = functional_mse(
        "0.8*x0",
        x_max=0.5,
    )

    assert mse >= 0.0
    assert np.isfinite(mse)


def test_exact_law_has_zero_numerical_functional_error():
    mse = functional_mse(
        "x0/(x0 + 1)",
        x_max=2.0,
    )

    assert mse < 1e-20


def test_exact_law_has_zero_kl():
    dkl = candidate_expected_dkl(
        "x0/(x0 + 1)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    assert dkl < 1e-12


def test_dkl_is_nonnegative():
    dkl = candidate_expected_dkl(
        "0.8*x0",
        x_max=0.5,
        sigma=0.1,
        N=100,
    )

    assert dkl >= 0.0


def test_rich_evaluation_contains_diagnostics():
    diagnostics = evaluate_expression(
        "x0/(x0 + 1)",
        x_max=2.0,
        sigma=0.05,
        N=100,
    )

    expected_keys = {
        "taxonomy_class",
        "taxonomy_name",
        "functional_mse",
        "candidate_dkl",
        "candidate_decision_error",
        "training_mse",
        "evaluation_mse",
        "surrogate_quality_ratio",
    }

    assert expected_keys.issubset(
        diagnostics.keys()
    )

    assert diagnostics["taxonomy_class"] == 1
    assert diagnostics["taxonomy_name"] == "Exact Symbolic"