import json
import time
import pandas as pd
from src.datasets import generate_dataset
from src.symbolic_recovery import run_pysr
from src.equivalence import classify_expression
from src.information import expected_kl_divergence

def run_pilot():
    with open("config/pilot_config.json") as f:
        config = json.load(f)

    results = []
    
    for cond in config["conditions"]:
        name, x_max, sigma, N = cond["name"], cond["x_max"], cond["sigma"], cond["N"]
        D_KL = expected_kl_divergence(x_max, sigma, N)
        print(f"--- Running {name} | X_max: {x_max} | Sigma: {sigma} | Theo D_KL: {D_KL:.2f} ---")
        
        for i in range(config["replicates"]):
            seed_x, seed_noise, seed_pysr = 1000+i, 2000+i, 3000+i
            X, Y = generate_dataset(N, x_max, sigma, seed_x, seed_noise)
            
            t0 = time.time()
            best_expr, pareto, _ = run_pysr(X, Y, seed_pysr, config["pysr_settings"])
            runtime = time.time() - t0
            
            tax_code, tax_name = classify_expression(str(best_expr), x_max, sigma)
            
            results.append({
                "condition": name, "x_max": x_max, "sigma": sigma, "N": N,
                "replicate": i, "D_KL": D_KL, "expression": str(best_expr),
                "taxonomy_class": tax_code, "taxonomy_name": tax_name, "runtime": runtime
            })
            
    df = pd.DataFrame(results)
    df.to_csv("results/pilot_results.csv", index=False)
    print("\nPilot complete. Results saved to results/pilot_results.csv")
    
if __name__ == "__main__":
    run_pilot()