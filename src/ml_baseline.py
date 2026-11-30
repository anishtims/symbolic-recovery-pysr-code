"""
black-box ML baseline for the physical-law identifiability study.
why: test whether strong predictive performance can occur without symbolic recovery of the underlying physical law.
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HIDDEN_LAYER_SIZES = (32, 32)
ACTIVATION = "tanh"
SOLVER = "lbfgs"
ALPHA = 1e-4
MAX_ITER = 50000
TOL = 1e-6
MAX_FUN = 100000


def build_mlp(seed):
    """
    construct the fixed black-box neural-network baseline.
    the feature X is standardized before fitting. the target Y is standardized through TransformedTargetRegressor and automatically transformed
    back to the original scale during prediction.

    parameters
    seed : int --> random seed for neural-network initialization.
    """

    regressor = Pipeline(
        [
            (
                "x_scaler",
                StandardScaler(),
            ),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                    activation=ACTIVATION,
                    solver=SOLVER,
                    alpha=ALPHA,
                    max_iter=MAX_ITER,
                    tol=TOL,
                    max_fun=MAX_FUN,
                    random_state=seed,
                    verbose=False,
                ),
            ),
        ]
    )

    model = TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
    )

    return model


def fit_mlp(X, Y, seed):
    """
    fit the fixed MLP baseline to noisy observations.
    parameters
    X : array-like, shape (N, 1); training inputs.
    Y : array-like, shape (N,); noisy training observations.

    seed : int --> model initialization seed.
    """

    model = build_mlp(
        seed=seed
    )

    model.fit(
        X,
        Y,
    )

    return model