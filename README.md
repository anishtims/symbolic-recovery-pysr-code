
# Search, Selection, and Information in Symbolic Recovery of Known Laws

Source code, configurations, saved results, and tests for a controlled study of symbolic regression using PySR.

**Author:** Anish Timalsina

The associated research manuscript and generated figures are not included in this repository.

## What this study does

Symbolic regression is usually judged by whether the single expression it returns matches a known law.
That outcome depends on three separable stages: the **search** (for PySR, its hall of fame), the
**selection rule** that picks one expression from the search output, and the **information** in the data.
The study separates them on the saturation law `f(x) = x/(1+x)` with Gaussian noise and `N = 100`, and
repeats the design on a Hill equation `x^2/(1+x^2)` and a relativistic velocity transformation
`(u-0.9)/(1-0.9u)`.

Main results (from the saved files in `results/`):

- With PySR's `model_selection="score"` rule, the generating rational family was returned in 0/10, 0/10, and
  10/10 runs in Conditions A, B, and C. The hall of fame contained it in **30/30** runs, and PySR's default
  `"best"` rule returned it in **30/30**.
- The score rule returned straight lines because it compares successive log-loss ratios without reference to
  the noise level.
- A least-squares oracle selects the rational family by BIC in at least 96% of simulated datasets, and its
  success rate follows the likelihood-ratio prediction `Phi(sqrt(D_L/2))`, with the best straight line as
  competitor.
- In a noise sweep (`X_max = 0.5`), PySR's default rule fails from `sigma = 0.05`, where the oracle still
  succeeds; in all 53 runs whose hall of fame lacked the rational form, a competing expression of at most five
  nodes already fit the sample at least as well.
- The 1% "exact recovery" criterion mostly reflects the sampling variability of the constants.
- Neural-network baseline comparisons depend strongly on regularization.
- On the Hill equation the score rule again returns a line in 30/30 runs while the default rule returns the
  law in 30/30. On the velocity law the default rule fails in 4/30 runs, and at 500 iterations the search
  misses the law in one run (the velocity main runs use 1500 iterations).

The scope is deliberately narrow: three laws (all rational, one operator set), one PySR version (0.18.0),
and budgets of 500 iterations (1500 for the velocity law). The results should be interpreted within this
experimental setup.

## Repository layout

```text
config/                  pilot_config.json, main_config.json (conditions, PySR and MLP settings)
src/                     library code: datasets, information measures (D_KL), PySR wrapper,
                         taxonomy/equivalence classification, metrics, MLP baseline, pilot
results/                 saved result tables used in the analysis (CSV and TXT), plus environment.txt
hall_of_fame/            PySR's output from the smoke test (smoke_test.py), kept for reference
results_it500/           velocity law, condition A, main runs at 500 iterations (search-budget comparison)
results_it1500/          velocity law pilot at 1500 iterations
tests/                   unit tests for the math, the taxonomy and the MLP baseline (pytest)
*.py (repo root)         experiment, analysis, and verification scripts
requirements.txt         original pinned dependencies (see "Environment")
```

### Scripts

| Script | Purpose | Main output |
|---|---|---|
| `smoke_test.py` | Checks that PySR and its Julia backend run | console |
| `calibrate_grid.py` | `D_KL` grid used to choose the three conditions | console |
| `src/pilot.py` | Pilot run (one dataset per condition, 5000 iterations) | `results/pilot_results.csv` |
| `calibrate_budget.py` | Search-budget calibration (500/1000/2500/5000 iterations) | `results/budget_calibration.csv` |
| `calibrate_robustness.py` | 18-run robustness check (3 datasets x 2 PySR seeds x 3 conditions) | `results/robustness_calibration.csv` |
| `main_experiment.py` | Main experiment: PySR (score rule) and fixed MLP, Conditions A-C | `results/main_results.csv` |
| `rerun_mlp.py` | Rerun of the fixed MLP with `max_iter = 50000`, `tol = 1e-6` (all 30 converge) | `results/mlp_results_v2.csv` |
| `merge_final_results.py` | Combines the 30 PySR rows with the 30 clean MLP rows | `results/final_results.csv` |
| `analyze_results.py` | First-pass statistics (Wilson intervals, Wilcoxon, bootstrap) | `results/*_statistics.csv`, `condition_summary.csv`, `recovered_parameters.csv` |
| `diagnose_hof.py` | Regenerates PySR's full hall of fame for all 30 datasets and applies each selection rule | `results/hof_rows_500.csv`, `results/hof_summary_500.csv` |
| `check_reproduction.py` | Checks numerically that regenerated score picks equal the stored expressions (30/30) | console |
| `analyze_selection_rules.py` | Recovery counts under other selection rules, from the saved hall of fame (no PySR runs) | `results/selection_rule_recovery.csv` |
| `oracle_baseline.py` | Least-squares oracle (line, quadratic, `x/(x+b)`, `Ax/(Bx+1)`; BIC/AIC) | `results/oracle_main_datasets.csv`, `results/oracle_montecarlo_summary.csv` |
| `mlp_regularization_check.py` | Compares the fixed MLP with a CV-tuned `alpha` | `results/mlp_regularization_check.csv` |
| `mlp_final_refit.py` | Clean, converged refit of the CV-tuned MLP (`max_iter = 50000`) | `results/mlp_cv_refit_final.csv` |
| `evaluate_best_rule.py` | PySR (score and default rule) vs fixed and CV-tuned MLP | `results/pysr_rules_vs_mlp.csv` |
| `sigma_sweep.py` | Noise sweep at fixed domain; also oracle-only curve and additional selection rules | `results/sweep_*.csv` |
| `final_checks.py` | Recomputes the final numerical analyses, including paired statistics and displacement checks | `results/final_checks.txt` |
| `laws.py`, `lawfit.py` | Further laws: definitions, competitors, taxonomy, predictions, oracle fits (no PySR) | `results/predictions_*.csv` |
| `noise_aware_selection.py` | Applies three noise-aware selection rules to the saved hall-of-fame tables | `results/noise_aware_selection.txt`, `*_summary.csv`, `*_perrun.csv` |
| `run_law.py` | Further laws: PySR runs that save the full hall of fame (resumable) | `results/<law>_<stage>_hof.csv` |
| `analyze_law.py` | Further laws: selection rules, oracle, displacement and exactness analysis | `results/<law>_<stage>_analysis.txt`, `*_perrun.csv` |
| `verify_paper_numbers.py` | Recomputes the numerical results for the saturation-law experiments | `results/verify_paper_numbers.txt` |
| `verify_newlaws_numbers.py` | Recomputes the numerical results for the further-law experiments | `results/verify_newlaws_numbers.txt` |

Each script's docstring states why it exists, its inputs, and its outputs. The hall-of-fame tables used in the
analysis are `results/hof_rows_500.csv`, `results/sweep_hof_rows.csv`, `results/hill2_main_hof.csv` and
`results/velocity_main_cond-*_hof.csv`. PySR writes temporary `hall_of_fame_*` files to the working directory
during a run.

## Environment

Experiments were run with:

- Python 3.12.5 on Windows (version 26H2)
- PySR 0.18.0 (SymbolicRegression.jl 0.24.1, Julia 1.10.0)
- NumPy 2.5.3, SciPy 1.13.0, scikit-learn 1.4.2, pandas 2.2.2, SymPy 1.12

`results/environment.txt` is the full `pip freeze` of the environment that produced the results.
`requirements.txt` holds the **original** pins, which include `numpy==1.26.4`; the results were produced with
NumPy 2.5.3. SciPy 1.13.0 documents support for NumPy below 2.3 and prints a warning with this combination;
it did not affect any run.

To recreate the environment as used for the results:

```bash
python -m venv venv
venv\Scripts\activate            # Windows (use `source venv/bin/activate` on Linux/macOS)
pip install -r results/environment.txt
```

(`pip install -r requirements.txt` also works but installs NumPy 1.26.4 instead.) PySR installs and manages
Julia automatically on first use via `juliacall`; run `python smoke_test.py` once to confirm the backend works.

## Reproducing the results

Run all commands from the repository root with the virtual environment active.

### From the saved results (no PySR required)

The saved tables in `results/` are enough to recompute the reported numerical analyses:

```bash
python final_checks.py
python sigma_sweep.py --summarize
python sigma_sweep.py --rules
python sigma_sweep.py --oracle-only
python verify_paper_numbers.py
python verify_newlaws_numbers.py
python -m pytest tests
```

`final_checks.py` writes `results/final_checks.txt`. Monte Carlo quantities use fixed seeds but may differ
in the third decimal on other platforms.

### Full experiment pipeline (requires PySR; many hours)

Approximate dependency order (each script's docstring lists its exact inputs and outputs):

```bash
python smoke_test.py
python calibrate_grid.py
python -m src.pilot
python calibrate_budget.py
python calibrate_robustness.py
python main_experiment.py
python rerun_mlp.py && python merge_final_results.py
python analyze_results.py
python diagnose_hof.py
python analyze_selection_rules.py
python oracle_baseline.py
python mlp_regularization_check.py && python mlp_final_refit.py
python evaluate_best_rule.py
python sigma_sweep.py
python final_checks.py
python run_law.py --law hill2 --stage main
python run_law.py --law velocity --stage main --niterations 1500
python analyze_law.py --law hill2 --stage main
python analyze_law.py --law velocity --stage main
python verify_paper_numbers.py && python verify_newlaws_numbers.py
```

A single PySR run at 500 iterations took about 2-2.5 minutes on the author's machine.

## Determinism and seeds

PySR is run with `deterministic=True` and a single process, so the same PySR/Julia versions reproduce the same
hall of fame for a given seed (the 30 stored expressions were reproduced 30/30). Other PySR or Julia versions
may behave differently. Seeds: dataset `i` uses input seed `1000+i` and noise seed `2000+i`; PySR uses
`3000+i`; the MLP uses `4000+i`. The three conditions use the same seeds, so they are not independent
samples. The noise sweep uses the same scheme at `X_max = 0.5`.

## Notes on specific result files

- `results/main_results.csv` is the **first** run (PySR and MLP). Its MLP rows are superseded by
  `results/mlp_results_v2.csv` (rerun with a larger iteration limit after convergence warnings; this changed
  9 of 30 fits). `results/final_results.csv` merges the 30 PySR rows with the 30 clean MLP rows and is the
  table used by the analysis scripts.
- The `"best"` and `"accuracy"` selection rules are applied to the saved hall-of-fame tables. In PySR 0.18.0
  `model_selection` is applied only after the search (`idx_model_selection` in `pysr/sr.py`), so this selects
  the same row a run with that option would return.
- The calibration runs (`budget_calibration.csv`, `robustness_calibration.csv`) examined only the
  score-selected expression and did not save the hall of fame. The header of `robustness_calibration.csv`
  has leading spaces, so read it with `pd.read_csv(..., skipinitialspace=True)`.
- In `hof_summary_500.csv` the column `score_pick_matches_stored` is a string comparison and is True for only
  5 rows. The regenerated score picks equal all 30 stored expressions as functions (`check_reproduction.py`).

## Checking the numbers

`python verify_paper_numbers.py` and `python verify_newlaws_numbers.py` recompute the numerical results
from the saved tables and print PASS or CHECK for each. The committed outputs in `results/` show 281 and
67 PASS, respectively.

## Author

Anish Timalsina

## License

This repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.