import numpy as np
from src.physical_law import f

def generate_dataset(N, x_max, sigma, seed_x, seed_noise):
    """Generates the observation model Y = f(X) + eps."""
    rng_x = np.random.default_rng(seed_x)
    rng_noise = np.random.default_rng(seed_noise)
    
    X = rng_x.uniform(0, x_max, size=(N, 1))
    Y = f(X.ravel()) + rng_noise.normal(0, sigma, size=N)
    return X, Y