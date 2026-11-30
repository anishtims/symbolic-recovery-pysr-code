from pysr import PySRRegressor


def run_pysr(X, Y, seed, config):
    """
    run PySR with a fixed symbolic search space and score-based model selection. the operator library and model-selection rule 
    remain constant across experimental conditions so that changes in recovery can be attributed to the data/information 
    conditions rather than to changing search protocols.
    """

    model = PySRRegressor(
        niterations=config.get(
            "niterations",
            500,
        ),

        binary_operators=[
            "+",
            "-",
            "*",
            "/",
        ],

        unary_operators=[],

        maxsize=config.get(
            "maxsize",
            15,
        ),

        model_selection="score",

        random_state=seed,

        deterministic=True,

        procs=0,

        temp_equation_file=True,

        verbosity=0,
    )

    model.fit(
        X,
        Y,
    )

    return (
        model.sympy(),
        model.equations_,
        model,
    )