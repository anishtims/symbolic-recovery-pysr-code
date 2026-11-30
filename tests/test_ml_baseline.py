import numpy as np

from src.datasets import generate_dataset
from src.ml_baseline import build_mlp, fit_mlp
from src.metrics import (
    evaluate_regressor,
    make_extrapolation_grid,
    make_interpolation_grid,
    mean_squared_error,
)


def test_mlp_can_be_constructed():
    model = build_mlp(
        seed=123
    )

    assert model is not None


def test_mlp_can_fit_small_dataset():
    X, Y = generate_dataset(
        N=40,
        x_max=1.0,
        sigma=0.02,
        seed_x=101,
        seed_noise=201,
    )

    model = fit_mlp(
        X,
        Y,
        seed=301,
    )

    predictions = np.asarray(
        model.predict(X),
        dtype=float,
    ).reshape(-1)

    assert predictions.shape == Y.shape
    assert np.all(
        np.isfinite(predictions)
    )


def test_evaluation_grids_are_correct():
    x_max = 2.0

    interpolation = make_interpolation_grid(
        x_max,
        n_points=100,
    )

    extrapolation = make_extrapolation_grid(
        x_max,
        n_points=100,
    )

    assert interpolation[0] == 0.0
    assert interpolation[-1] == x_max

    assert extrapolation[0] == 2.0 * x_max
    assert extrapolation[-1] == 5.0 * x_max

    assert np.all(
        interpolation <= x_max
    )

    assert np.all(
        extrapolation > x_max
    )


def test_mse_is_zero_for_identical_arrays():
    values = np.array(
        [0.0, 1.0, 2.0]
    )

    assert (
        mean_squared_error(
            values,
            values,
        )
        == 0.0
    )


def test_mlp_evaluation_returns_all_metrics():
    X, Y = generate_dataset(
        N=40,
        x_max=1.0,
        sigma=0.02,
        seed_x=111,
        seed_noise=222,
    )

    model = fit_mlp(
        X,
        Y,
        seed=333,
    )

    metrics = evaluate_regressor(
        model,
        X,
        Y,
        x_max=1.0,
        n_points=200,
    )

    required_keys = {
        "training_mse",
        "interpolation_mse",
        "interpolation_max_abs_error",
        "extrapolation_mse",
        "extrapolation_max_abs_error",
    }

    assert required_keys.issubset(
        metrics.keys()
    )

    for value in metrics.values():
        assert np.isfinite(value)