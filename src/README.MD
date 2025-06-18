# Project Overview

The codebase is organized into multiple Jupyter notebooks, each corresponding to a specific variant of the developed method:

- **`fastGradientMethod.ipynb`**: Contains the standard implementation of the fast gradient method.
- **`fastGradientMethodWithOpt.ipynb`**: Uses the optimal value of the objective function to dynamically choose the parameter `μ` at each iteration.
- **`fastGradientMethodWithoutOpt.ipynb`**: Implements a variant that dynamically chooses `μ` at each iteration, without using the optimal value.

## Supplementary Notebooks

- **`plots.ipynb`**: Generates the relevant plots used for analysis and presentation.
- **`solver.ipynb`**: Solves the test instances using the `SCS` solver.

## Utility Scripts

Three utility scripts support the main notebooks:

- **`getProblemData.py`**: Reads the DMX instance files and processes the problem data.
- **`plots.py`**: Defines plotting functions used in `plots.ipynb`.
- **`gradientUtils.py`**: Contains shared utility functions for all three fast gradient method variants.

## Results

The `results` folder contains all output data from the experiments. Each result is stored as a `.pkl` file containing a dictionary data structure for easy inspection and further analysis. The files are organized into subfolders according to the method used and the instance name.

- The root of the `results` directory contains the outputs produced by `solver.ipynb`, which include results from the `SCS` solver.
- The subdirectories `fastGradientClassic`, `fastGradientWithOpt`, and `fastGradientWithoutOpt` correspond to the classic and two variants of the fast gradient method. Each of these subdirectories contains:
  - A folder for each problem instance, named accordingly.
  - Inside each instance folder:
    - A `.pkl` file containing the results.
    - Any generated plots related to that specific run, if available.

This structure ensures results are well-organized and easily navigable for analysis or reproduction.
