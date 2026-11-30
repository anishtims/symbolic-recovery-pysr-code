import numpy as np
import scipy.integrate as integrate
from src.physical_law import f

def domain_optimal_polynomial(x_max):
    # calculate a1, a2 for the L2 optimal zero-intercept quadratic
    M11 = (x_max**3) / 3.0
    M12 = (x_max**4) / 4.0
    M22 = (x_max**5) / 5.0
    M = np.array([[M11, M12], [M12, M22]])
    
    b1 = (x_max**2)/2.0 - x_max + np.log(1.0 + x_max)
    b2 = (x_max**3)/3.0 - (x_max**2)/2.0 + x_max - np.log(1.0 + x_max)
    b = np.array([b1, b2])
    
    a1, a2 = np.linalg.solve(M, b)
    return a1, a2

def numerical_projection_check(x_max):
    # numerical check using SciPy quadrature
    M11, _ = integrate.quad(lambda x: x**2, 0, x_max)
    M12, _ = integrate.quad(lambda x: x**3, 0, x_max)
    M22, _ = integrate.quad(lambda x: x**4, 0, x_max)
    b1, _  = integrate.quad(lambda x: (x**2) / (1+x), 0, x_max)
    b2, _  = integrate.quad(lambda x: (x**3) / (1+x), 0, x_max)
    return np.linalg.solve(np.array([[M11, M12], [M12, M22]]), np.array([b1, b2]))