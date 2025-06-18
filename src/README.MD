# Project Overview

The codebase is organized into multiple python scripts.

## Main scripts
- **`main.py`**: Contains the code to run all the instances with the different methods.
- **`fastGradientMethods.py`**: Contains
  - the standard implementation of the fast gradient method,
  - the version that uses the optimal value of the objective function to dynamically choose the parameter `μ` at each iteration,
  - the variant that dynamically chooses `μ` at each iteration, without using the optimal value.
- **`plots.py`**: Generates the relevant plots used for the presentation and has to be ran after computing the results for the test matrix (named `instances generation\AAA.dmx`) and the other matrix. The plots are also present in the report (`instances generation\rmfgen\dmx\4-4-500.dmx`).

## Utility Scripts

Three utility scripts support the main python files:

- **`solver.py`**: Contains the function that solves the test instances using the `SCS` solver.
- **`getProblemData.py`**: Reads the DMX instance files and processes the problem data.
- **`gradientUtils.py`**: Contains shared utility functions for all three fast gradient method variants.

## Results

As output you will obtain a new folder called `result`, containing all output data from the experiments. Each result is stored as a `.pkl` file containing a dictionary data structure for easy inspection and further analysis. The files are organized into subfolders according to the method used and the instance name.

- The root of the `results` directory contains the outputs produced by the `SCS` solver.
- The subdirectories `fast gradient classic`, `fast gradient with opt`, and `fast gradient without opt` correspond to the classic and two variants of the fast gradient method. Each of these subdirectories contains:
  - A folder for each problem instance, named accordingly.
  - Inside each instance folder:
    - A `.pkl` file containing the results.
    - Any generated plots related to that specific run, if available.

