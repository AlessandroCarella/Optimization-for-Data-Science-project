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

def saveDataFG (methodName, problemMdxFilePath, converged, lam_final, grad_norms, f_obbs, x_stars, phi_values, numIter):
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

def saveDataSolver (problemMdxFilePath, solverResult, solverX):
    resultFolder = path.join("results")
    if not path.exists (resultFolder): 
        os.makedirs(resultFolder, exist_ok=True)
    
    with open ("results\\" + path.basename(problemMdxFilePath) + " solver results.pkl", "wb") as f:
        pickle.dump({
            "f_opt":solverResult.value, 
            "x_opt":solverX, 
            "num_iters": solverResult.solver_stats.num_iters
            }, f)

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
        