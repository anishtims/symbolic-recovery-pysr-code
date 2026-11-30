import pysr
import numpy as np

def smoke_test():
    print("Initializing PySR and Julia backend...")
    model = pysr.PySRRegressor(
        niterations=5, binary_operators=["+", "*"], populations=2, procs=0, random_state=42, verbosity=0
    )
    X = np.random.randn(10, 1)
    Y = 2.0 * X[:, 0] + 1.0
    print("Running tiny symbolic regression task...")
    model.fit(X, Y)
    print(f"Smoke test passed! Best equation found: {model.sympy()}")

if __name__ == "__main__":
    smoke_test()