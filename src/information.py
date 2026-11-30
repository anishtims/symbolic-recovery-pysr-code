import numpy as np
import scipy.integrate as integrate
from scipy.stats import norm
from src.physical_law import f
from src.projection import domain_optimal_polynomial

def expected_kl_divergence(x_max, sigma, N):
    """Calculates D_KL theoretically."""
    a1, a2 = domain_optimal_polynomial(x_max)
    
    def squared_diff(x):
        return (f(x) - (a1*x + a2*x**2))**2
    
    integral_sq_diff, _ = integrate.quad(squared_diff, 0, x_max)
    expected_sq_diff = integral_sq_diff / x_max
    return (N / (2.0 * sigma**2)) * expected_sq_diff

def decision_error_probability(D_KL):
    """P_f(Lambda < 0) = Phi(-sqrt(D_KL/2))"""
    return norm.cdf(-np.sqrt(D_KL / 2.0))

def required_dkl_for_error(alpha):
    """Converts a desired error probability to required D_KL."""
    z = norm.ppf(alpha)
    return 2.0 * (z**2)