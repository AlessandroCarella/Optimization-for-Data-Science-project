
# Optimization for Data Science – Project 41

This repository contains the implementation and analysis for **Project 41** of the *Optimization for Data Science* course (2024-2025)

## Authors

* Erica Neri (682010)
* Alessandro Carella (673380)

## Problem Overview

The project addresses a **quadratic minimum-cost flow problem** on a directed graph, characterized by:

- A **convex separable quadratic function**.
- **Linear equality constraints** representing flow conservation.
- **Box constraints** (lower and upper bounds) on the decision variable.

The problem formulation is as follows:

```
minimize   ½ xᵀQx + qᵀx
subject to Ex = b
0 ≤ x ≤ u
````

Where:
- `x` is the vector of flow variables.
- `Q` is a positive semidefinite diagonal cost matrix.
- `q` is the linear cost vector.
- `E` is the node-arc incidence matrix.
- `b` is the supply/demand vector.
- `u` is the upper capacity bound vector.

## How to Run

1. Install Python dependencies:
```
   pip install -r requirements.txt
````

3. Run the main.py script first (suggested to run only the test run, since the computation takes a long time on the bigger matrices).

4. Run the plots.py script to recreate the plots present in the report.
