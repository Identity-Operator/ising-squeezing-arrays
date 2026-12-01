# A two-number rule for spin squeezing in imperfect atom arrays

Code and data for *A two-number rule for spin squeezing in imperfect atom arrays*.
We use the exact solution of Ising dynamics from a product state to compute the spin squeezing of two-dimensional atom arrays with holes, different shapes, dephasing, spontaneous emission and Rydberg-dressed (soft-core) couplings, and we test a parameter-free formula F(κ, ε) for the optimal squeezing against it.
The repository holds the Julia simulation code, the run scripts that produced every data set, the CSV data, the Python scripts that make the paper figures, and the validation checks.

**Paper:** H.-L. Nguyen and T.-V. Truong, [arXiv:2611.39668](https://arxiv.org/abs/2611.39668) (2026).

## Requirements

- **Julia** 1.10 or newer (tested with 1.13). Only the standard library is used (`LinearAlgebra`, `Random`, `Statistics`, `Printf`, `Base.Threads`), so no package installation is needed. Run with threads: `julia -t auto ...`.
- **Python 3** (tested with 3.14) with `numpy` and `matplotlib`.

## Layout

```
src/             core Julia code
  squeezing_exact.jl  exact Ising squeezing for arbitrary couplings J_ij (any geometry, holes), with pure dephasing
  emission_exact.jl   exact Ising squeezing with spontaneous emission
runs/            production runs; each writes CSV files to data/
  formula_theory.jl   the formula F(kappa, epsilon) and the exact optimum for the 16x16 arrays
  formula_emission.jl the formula with spontaneous emission (included by other run scripts)
analysis/        figure scripts (read data/, write paper/figures/); paper_style.py is the shared figure style
validation/      checks of the exact solver and of the derivation of F
data/            CSV results behind every figure and table
paper/figures/   the figures of the paper (PDF and PNG)
```

All scripts locate `src/`, `data/` and `paper/figures/` relative to their own file, so they can be run from any directory.

## Figures and tables

| Paper | Figure file | Analysis script | Data (`data/`) | Run script(s) (`runs/`) |
|---|---|---|---|---|
| Fig. 1 | `fig_holes_arrays` | `plot_holes.py` | `holes_arrays.csv` | `figure_data_holes.jl` |
| Fig. 2 | `fig_holes_squeezing` | `plot_holes.py` | `holes_curves.csv`, `defects.csv` | `figure_data_holes.jl`, `explore_defects.jl` |
| Fig. 3 | `formula_fig` | `formula_analysis.py` | `formula_results.csv`, `formula_validation.csv`, `formula_corrections.csv` | `formula_theory.jl`, `formula_validate.jl`, `formula_corrections.jl` |
| Fig. 4 | `formula_fig_plane` | `formula_analysis.py` | same as Fig. 3 | same as Fig. 3 |
| Table I | – | `formula_analysis.py` (writes `formula_accuracy.csv`) | same as Fig. 3 | same as Fig. 3 |
| Fig. 5 | `fig_design_rules` | `plot_design_rules.py` | `design_geometry.csv`, `defects.csv` | `design_and_dephasing.jl`, `explore_defects.jl` |
| Fig. 6 | `fig_dephasing` | `plot_dephasing.py` | `dephasing.csv` | `design_and_dephasing.jl` |
| Fig. 7 | `fig_emission` | `plot_emission.py` | `emission.csv`, `emission_formula_12x12.csv`, `emission_validate.csv` | `emission_softcore_run.jl`, `emission_formula_12x12.jl`, `formula_emission_validate.jl` |
| Fig. 8 | `fig_softcore` | `plot_softcore.py` | `softcore.csv`, `experiment_eckner.csv` | `emission_softcore_run.jl`, `experiment_eckner.jl` |

`formula_corrections.jl` reads the exact optima from `formula_results.csv`, so run `formula_theory.jl` first.

## Reproducing

```bash
julia -t auto runs/explore_defects.jl        # any run script; output goes to data/
python3 analysis/plot_holes.py               # each analysis script makes one or two paper figures
```

Long runs print their stage, progress and elapsed time.

## Validation

- `validation/validate_exact.jl` checks the exact solution against brute-force evolution of small arrays and against one-axis twisting.
- `validation/derivcheck_terms.jl` and `validation/derivcheck_quartic.jl` check the steps of the derivation of F(κ, ε) (App. B of the paper) against the exact moments.

## License

MIT, see `LICENSE`.
