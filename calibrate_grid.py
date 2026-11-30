import numpy as np
from src.information import expected_kl_divergence, decision_error_probability

N = 100

x_max_vals = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
sigma_vals = [0.01, 0.02, 0.05, 0.10]

print(f"{'X_max':<8} | {'Sigma':<8} | {'D_KL':<12} | {'P_error':<12}")
print("-" * 50)

for x_max in x_max_vals:
    for sigma in sigma_vals:
        dkl = expected_kl_divergence(
            x_max,
            sigma,
            N
        )

        p_error = decision_error_probability(dkl)

        print(
            f"{x_max:<8.2f} | "
            f"{sigma:<8.3f} | "
            f"{dkl:<12.4f} | "
            f"{p_error:<12.4f}"
        )