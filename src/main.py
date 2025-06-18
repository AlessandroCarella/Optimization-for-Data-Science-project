from os import path
import os
import pickle
from datetime import datetime
import numpy as np

from getProblemData import getProblemData
from solver import solver
from fastGradientMethods import fastGradientMethod, fastGradientMethodWithOpt, fastGradientMethodWithoutOpt

# Parameters
max_iter = 150000 # Maximum number of iterations
epsilon = 1e-3 # Stopping tolerance
# Values for the generation of Q
alpha = 100
rho = 0.3

probelm_paths = [
    "instances generation\AAA.dmx",
    "instances generation\\rmfgen\\dmx\\4-4-500.dmx",
    "instances generation\\rmfgen\\dmx\\4-8-100.dmx",
    "instances generation\\rmfgen\\dmx\\4-8-500.dmx",
    "instances generation\\rmfgen\\dmx\\4-16-500.dmx",
]

# Function to save the results of the fast gradient methods
def saveDataFG (methodName, problemMdxFilePath, converged, lam_final, grad_norms, f_obbs, x_stars, phi_values, numIter):
    """
    Parameters:
        methodName (str):                    Name of the optimization method used.
        problemMdxFilePath (str):            Path to the problem definition file (.mdx).
        converged (bool):                    True if converged before max_iter.
        lam_final (numpy.ndarray):           Final dual variable lambda.
        grad_norms (list of float):          Norms of the dual gradient.
        f_obbs (list):                       Primal objective estimates.
        x_stars (list):                      List of optimal solution candidates found.
        phi_values (list of float):          Dual objective values.
        numIter (int):                       Total number of iterations performed.

    Results:
        - Creates the result directory if it doesn't exist.
        - Serializes and saves the data as a pickle file named
        "<problem_name> saveData.pkl" in the appropriate "results" subfolder.

    """

    resultFolder = path.join("results", methodName, path.basename(problemMdxFilePath))
    if not path.exists (resultFolder): 
        os.makedirs(resultFolder, exist_ok=True)
    
    saveData = {
        "converged": converged,
        "lambda_opt":lam_final, 
        "grad_norms":grad_norms, 
        "f_obbss":f_obbs, 
        "x_stars":x_stars, 
        "phi_values":phi_values, 
        "numIter": numIter, 
        "maxIter":max_iter
    }
    with open(path.join(resultFolder, f'{path.basename(problemMdxFilePath)} saveData.pkl'), 'wb') as f:
        pickle.dump(saveData, f)

# Save the solver results
def saveDataSolver (problemMdxFilePath, solverResult, solverX):
    """
    Parameters:
        problemMdxFilePath (str):            Path to the problem definition file (.mdx).
        solverResult (cvxpy.Problem):        Result object returned by the solver,
                                                containing the optimal value.
        solverX (numpy.ndarray):             Optimal solution returned by the solver.

    Results:
        - Creates the result directory if it doesn't exist.
        - Serializes and saves the data as a pickle file named
            "<problem_name> solver results.pkl" in the "results" folder.
    """
    
    resultFolder = path.join("results")
    if not path.exists (resultFolder): 
        os.makedirs(resultFolder, exist_ok=True)
    
    with open ("results\\" + path.basename(problemMdxFilePath) + " solver results.pkl", "wb") as f:
        pickle.dump({
            "f_opt":solverResult.value, 
            "x_opt":solverX, 
            "num_iters": solverResult.solver_stats.num_iters
            }, f)

# Main function to run the solvers and fast gradient methods on the problem instances
if __name__ == "__main__":
    for problemMdxFilePath in probelm_paths:
        print('Loading data from:');
        print(path.abspath(problemMdxFilePath));
        Q, q, E, u, b = getProblemData(problemMdxFilePath, alpha, rho)

        print ("_________________________________________________________________________________")
        print ("Running solver on instance", path.basename(problemMdxFilePath))

        solverResult, solverX = solver(Q, q, E, u, b)
        print("Objective value for file", path.basename(problemMdxFilePath) , "is:", solverResult.value, "with", solverResult.solver_stats.num_iters, "iterations")
        
        saveDataSolver (problemMdxFilePath=problemMdxFilePath, solverResult=solverResult, solverX=solverX)
        
        print ("_________________________________________________________________________________")
        print ("Running fast gradient method classic on instance", path.basename(problemMdxFilePath))

        converged, lam_final, grad_norms, f_obbs, phi_values, x_stars, numIter = fastGradientMethod (E, q, u, b, Q, max_iter, epsilon)
        
        saveDataFG(
            methodName="fast gradient classic",
            problemMdxFilePath=problemMdxFilePath,
            converged=converged,
            lam_final=lam_final,
            grad_norms=grad_norms,
            f_obbs=f_obbs,
            x_stars=x_stars,
            phi_values=phi_values,
            numIter=numIter
        )

        print ("_________________________________________________________________________________")
        print ("Running fast gradient method with opt on instance", path.basename(problemMdxFilePath))

        with open ("results\\" + path.basename(problemMdxFilePath) + " solver results.pkl", "rb") as f:
            f_opt = pickle.load(f)["f_opt"]
        convergedWith, lam_finalWith, grad_normsWith, f_obbsWith, phi_valuesWith, x_starsWith, step_sizesWith, mu_valuesWith, numIterWith = fastGradientMethodWithOpt (E, q, u, b, Q, max_iter, epsilon, f_opt)

        saveDataFG(
            methodName="fast gradient with opt",
            problemMdxFilePath=problemMdxFilePath,
            converged=convergedWith,
            lam_final=lam_finalWith,
            grad_norms=grad_normsWith,
            f_obbs=f_obbsWith,
            x_stars=x_starsWith,
            phi_values=phi_valuesWith,
            numIter=numIterWith
        )
        print ("_________________________________________________________________________________")

        print ("Running fast gradient method without opt on instance", path.basename(problemMdxFilePath))
        convergedWithout, lam_finalWithout, grad_normsWithout, f_obbsWithout, phi_valuesWithout, x_starsWithout, step_sizesWithout, numIterWithout = fastGradientMethodWithoutOpt (E, q, u, b, Q, max_iter, epsilon)

        saveDataFG(
            methodName="fast gradient without opt",
            problemMdxFilePath=problemMdxFilePath,
            converged=convergedWithout,
            lam_final=lam_finalWithout,
            grad_norms=grad_normsWithout,
            f_obbs=f_obbsWithout,
            x_stars=x_starsWithout,
            phi_values=phi_valuesWithout,
            numIter=numIterWithout
        )

        print ("_________________________________________________________________________________")
        print ("_________________________________________________________________________________")
        print ("_________________________________________________________________________________")
        