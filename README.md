# Optimization for Data Science – Project 41

A Python implementation of a smoothed Lagrangian dual algorithm, solved with Nesterov's fast gradient method, for convex quadratic separable min-cost flow problems. The results are compared with the CVXPY/SCS solver.

## Overview

Project 41 for the Optimization for Data Science course, MSc in Data Science and Business Informatics, University of Pisa, A.Y. 2024/25.

The problem is a quadratic minimum-cost flow problem on a directed graph:

```
minimize   xᵀQx + qᵀx
subject to Ex = b
           0 ≤ x ≤ u
```

where:
- `x` is the vector of flow variables.
- `Q` is a positive semidefinite diagonal cost matrix. Some diagonal entries can be zero.
- `q` is the linear cost vector.
- `E` is the node-arc incidence matrix of a connected directed graph.
- `b` is the supply/demand vector.
- `u` is the upper capacity bound vector.

Two approaches are compared:
- A Lagrangian dual algorithm with smoothing, solved with Nesterov's fast gradient method, in three variants: constant smoothing parameter μ, μ adapted using the known optimal value, and μ adapted without it.
- The off-the-shelf SCS solver through CVXPY.

Status: completed (A.Y. 2024/25), not maintained.

## Report

The project report covers:

- The constraints `Ex = b` are relaxed with multipliers λ. The Lagrangian separates into one-dimensional box-constrained problems, and the gradient of the dual is `Ex* − b`.
- Zero diagonal entries in `Q` make the problem non-invertible, so a smoothing term μ‖x‖² is added, with μ = ε/(2K), K = ‖u‖², and Lipschitz constant L = ‖E‖²/μ.
- The fast gradient method uses θ_k = 2/(k+2) and step size t = 1/(L + 1e-5).
- The two dynamic variants set μ from the gap to the known optimum, or from a schedule that does not need the optimum.
- The instances are DIMACS `.dmx` networks (q, u, b, E). `Q` is generated randomly around q/u, with an interval width scaled by α and a fraction ρ of entries set to zero. The experiments use ε = 10⁻³, α = 100 and ρ = 0.3.
- Conclusions: SCS needed far fewer iterations and stayed accurate on every instance. The fast gradient method works well on easy instances, and knowing the optimal value lowers its error. Without it, the error grows with instance complexity, which the report attributes to a very small μ. The constant-μ variant converged poorly and was left out of the final comparison.

## Tech Stack

Python, NumPy, SciPy, CVXPY (SCS solver), Matplotlib.

## Getting Started

### Requirements

- Python 3 with pip.
- Windows: the instance and result paths in `src/main.py` and `src/plots.py` are hard-coded with backslashes, so the scripts fail on Linux and macOS as written.

### Installation

```bash
pip install -r requirements.txt
```

### Running

Run both scripts from the repository root, since every path is relative to it.

1. Run the experiments. `src/main.py` runs the SCS solver and the three fast gradient variants on all five instances (at most 150,000 iterations each) and saves the results under `results/`. The larger instances take a long time. To run only the small test instance, keep just `instances generation\AAA.dmx` in the `probelm_paths` list in `src/main.py`.

   ```bash
   python src/main.py
   ```

2. Create the plots. `src/plots.py` needs the results for `AAA.dmx` and `4-4-500.dmx` from step 1, and saves the plots as PNG files into the matching `results/` subfolders.

   ```bash
   python src/plots.py
   ```

## Project Structure

```
src/
  main.py                  Runs the solver and all fast gradient variants on every instance
  fastGradientMethods.py   The three fast gradient method variants
  plots.py                 Plots for the test instance and 4-4-500
  solver.py                Solves an instance with CVXPY and SCS
  getProblemData.py        Reads a .dmx file and builds Q, q, E, u, b
  gradientUtils.py         Utilities shared by the fast gradient variants
instances generation/
  AAA.dmx                  Small test instance
  rmfgen/                  RMFGEN generator (C source) and the generated instances in dmx/
```

The instances in `instances generation/rmfgen/dmx/` were generated with RMFGEN, a DIMACS max-flow generator by Goldfarb and Grigoriadis, contributed by Tamas Badics and extended with cost and demand parameters by Jordi Castro (see `instances generation/rmfgen/readme`). The `sbatch` script runs it with frame size `a`, depth `b` and capacity range up to `c`; each instance is named `a-b-c`.

`src/main.py` writes its output to a `results/` folder. Each result is a `.pkl` file containing a dictionary.
- The root of `results/` holds the SCS solver results (`<instance> solver results.pkl`).
- The subfolders `fast gradient classic`, `fast gradient with opt` and `fast gradient without opt` hold the results of the three fast gradient variants. Each has one folder per instance, with a `<instance> saveData.pkl` file and the plots for that run, if any.

## Results

Final comparison from the report, with a cap of 150,000 iterations (iterations / objective value):

| Instance | FG with optimal value | FG without optimal value | SCS |
|---|---|---|---|
| Test instance | — / 277.9400 | 1680 / 277.9515 | 25 / 277.9190 |
| rmfgen 4-4-500 | 150000 / 365912.4916 | 150000 / 368963.1100 | 675 / 373214.4171 |
| rmfgen 4-8-100 | 150000 / 408731.5520 | 150000 / 743103.4740 | 800 / 420140.9819 |
| rmfgen 4-8-500 | 150000 / 372595.3829 | 150000 / 320478.9815 | 775 / 231211.1281 |
| rmfgen 4-16-500 | 150000 / 549087.0860 | 150000 / 3030360.9037 | 2925 / 598035.2890 |

Relative error against SCS (with / without the optimal value):

| Instance | With | Without |
|---|---|---|
| Test instance | 7.6e-5 | 1.2e-4 |
| rmfgen 4-4-500 | 2.0e-2 | 1.1e-2 |
| rmfgen 4-8-100 | 2.7e-2 | 7.7e-1 |
| rmfgen 4-8-500 | 6.1e-1 | 3.9e-1 |
| rmfgen 4-16-500 | 8.2e-2 | 4.1e+0 |

## Authors

- Alessandro Carella
- Erica Neri

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
