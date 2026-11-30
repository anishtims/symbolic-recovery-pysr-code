"""
evaluation metrics for prediction, interpolation, and extrapolation.
three quantities are:
1. training prediction: fit to the actual noisy observations.
2. interpolation: error against the noiseless true law inside the observed domain.
3. extrapolation: error against the noiseless true law outside the observed domain.
"""

import numpy as np
from src.physical_law import f

def mean_squared_error(
    y_true,
    y_pred,
):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have identical shapes."
        )

    if not np.all(
        np.isfinite(y_true)
    ):
        raise ValueError(
            "y_true contains non-finite values."
        )

    if not np.all(
        np.isfinite(y_pred)
    ):
        return np.inf

    return float(
        np.mean(
            (y_pred - y_true) ** 2
        )
    )


def make_interpolation_grid(
    x_max,
    n_points=2000,
):
    
    # to create a noiseless evaluation grid inside the observed domain.
    if x_max <= 0:
        raise ValueError(
            "x_max must be positive."
        )

    return np.linspace(
        0.0,
        x_max,
        n_points,
    )


def make_extrapolation_grid(
    x_max,
    lower_factor=2.0,
    upper_factor=5.0,
    n_points=2000,
):
    """
    to create a genuinely out-of-domain extrapolation grid.
    default: [2*x_max, 5*x_max]
    """
    if x_max <= 0:
        raise ValueError(
            "x_max must be positive."
        )

    if lower_factor <= 1.0:
        raise ValueError(
            "lower_factor must exceed 1."
        )

    if upper_factor <= lower_factor:
        raise ValueError(
            "upper_factor must exceed lower_factor."
        )

    return np.linspace(
        lower_factor * x_max,
        upper_factor * x_max,
        n_points,
    )


def evaluate_training_predictions(
    model,
    X,
    Y,
):
    predictions = np.asarray(
        model.predict(X),
        dtype=float,
    ).reshape(-1)

    targets = np.asarray(
        Y,
        dtype=float,
    ).reshape(-1)

    return mean_squared_error(
        targets,
        predictions,
    )


def evaluate_function_on_grid(
    predict_fn,
    x_grid,
):
    """
    evaluate any callable predictor on a 1D x-grid; the predictor should accept shape (N, 1) input.
    """
    X_grid = np.asarray(
        x_grid,
        dtype=float,
    ).reshape(-1, 1)

    predictions = np.asarray(
        predict_fn(X_grid),
        dtype=float,
    ).reshape(-1)

    truth = f(
        X_grid.reshape(-1)
    )

    mse = mean_squared_error(
        truth,
        predictions,
    )

    max_absolute_error = float(
        np.max(
            np.abs(
                predictions - truth
            )
        )
    )

    return {
        "mse": mse,
        "max_absolute_error": max_absolute_error,
    }


def evaluate_regressor(
    model,
    X_train,
    Y_train,
    x_max,
    n_points=2000,
):
    """
    evaluate a fitted regression model on training, interpolation, and extrapolation domains.
    """

    training_mse = evaluate_training_predictions(
        model,
        X_train,
        Y_train,
    )

    interpolation_grid = (
        make_interpolation_grid(
            x_max,
            n_points=n_points,
        )
    )

    extrapolation_grid = (
        make_extrapolation_grid(
            x_max,
            n_points=n_points,
        )
    )

    interpolation = evaluate_function_on_grid(
        model.predict,
        interpolation_grid,
    )

    extrapolation = evaluate_function_on_grid(
        model.predict,
        extrapolation_grid,
    )

    return {
        "training_mse": training_mse,

        "interpolation_mse": (
            interpolation["mse"]
        ),

        "interpolation_max_abs_error": (
            interpolation["max_absolute_error"]
        ),

        "extrapolation_mse": (
            extrapolation["mse"]
        ),

        "extrapolation_max_abs_error": (
            extrapolation["max_absolute_error"]
        ),
    }