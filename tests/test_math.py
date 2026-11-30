import numpy as np
from src.projection import domain_optimal_polynomial, numerical_projection_check
from src.information import expected_kl_divergence
from src.physical_law import f


def test_projection_analytic_vs_numeric():
    x_max = 1.0

    a_ana = domain_optimal_polynomial(x_max)
    a_num = numerical_projection_check(x_max)

    np.testing.assert_allclose(
        a_ana,
        a_num,
        rtol=1e-5
    )


def test_kl_divergence_non_negative():
    dkl = expected_kl_divergence(
        x_max=1.0,
        sigma=0.1,
        N=100
    )

    assert dkl > 0


def test_llr_monte_carlo_distribution():
    """
    validates that the empirical Monte Carlo distribution of Lambda matches the theoretically derived: Lambda ~ N(D_KL, 2 * D_KL)
    the simulation is vectorized with NumPy for efficient execution and uses a fixed random seed for reproducibility.
    """

    # fixed seed makes the test deterministic and reproducible
    rng = np.random.default_rng(42)

    x_max = 1.0
    sigma = 0.1
    N = 100
    N_sims = 20_000

    # generate one fixed set of observation locations
    X = rng.uniform(
        0,
        x_max,
        size=N
    )

    a1, a2 = domain_optimal_polynomial(x_max)

    g_X = a1 * X + a2 * (X**2)
    f_X = f(X)

    D_KL_cond = np.sum(
        (f_X - g_X)**2
    ) / (2 * sigma**2)

    noise = rng.normal(
        0,
        sigma,
        size=(N_sims, N)
    )

    Y = f_X + noise

    # log-likelihood under the true physical law f
    L_f = -np.sum(
        (Y - f_X)**2,
        axis=1
    ) / (2 * sigma**2)

    # log-likelihood under the quadratic approximation g
    L_g = -np.sum(
        (Y - g_X)**2,
        axis=1
    ) / (2 * sigma**2)

    # log-likelihood ratio.
    lambdas = L_f - L_g

    empirical_mean = np.mean(lambdas)
    empirical_variance = np.var(lambdas)
    """
    theoretical:
        E[Lambda | X] = D_KL_cond
        Var[Lambda | X] = 2 * D_KL_cond
    """
    np.testing.assert_allclose(
        empirical_mean,
        D_KL_cond,
        rtol=0.05
    )

    np.testing.assert_allclose(
        empirical_variance,
        2 * D_KL_cond,
        rtol=0.05
    )
