import numpy as np
import time

from gradientUtils import computeMu, getLipschitzConstant, findIndexesForLamiff, computeGradient, computeLagrangian

def fastGradientMethod(E, q, u, b, Q, max_iter, epsilon):
    print('Initializing fast gradient method.')
    print ("The E matrix is:\n", E.todense())
    print ("The Q matrix is:\n", Q.todense())

    mu = computeMu(u, epsilon)
    lipschitzConstant = getLipschitzConstant(E, mu)
    stepSize = 1 / lipschitzConstant

    start_time = time.time()  # Start timer

    n, _ = E.shape

    # Trackers initialization
    grad_norms = np.zeros(max_iter)
    lambda_lagrangian_values = np.zeros(max_iter)

    # Fast retrieval of indexes for lambda differences
    nodes_start, nodes_end = findIndexesForLamiff(q, E)

    # Variables initialization
    lam = np.zeros(n)  # "lambda" is a reserved word in Python, so "lam" is used
    print ("Initially lambda is set to", lam)
    theta = 1.0
    v = lam.copy()

    for k in range(max_iter):
        print (f"\n--------------------iteration {k}-----------------------")
        # a)
        y = (1 - theta) * lam + theta * v

        lam_i = lam[nodes_start] 
        lam_j = lam[nodes_end]

        print ("Remember, the value of u is", u)
        x_star = solvePrimalSubproblem(q, u, Q, mu, lam_i, lam_j, nodes_start, nodes_end, lam)
        print ("The final value of x* is", x_star)
        grad_lambda = computeGradient(E, x_star, b)
        print ("Gradient value at iteration", k, "is", grad_lambda)
        # b)
        lam_new = y - stepSize * grad_lambda
        print ("Lambda value at iteration", k, "is", lam_new)

        # c)
        v = lam + (1/theta) * (lam_new - lam)

        # Update lambda and theta for next iteration
        lam = lam_new
        theta = 2 / ((k+1) + 2) # k+1 because iterating from 0

        # Update trackers
        grad_norms[k] = np.linalg.norm(grad_lambda)
        lambda_lagrangian_values[k] = computeLagrangian(Q, x_star, b, u, q, mu, lam_i, lam_j, lam, nodes_start, nodes_end)
        
        # Stopping criterion check
        if grad_norms[k] < epsilon:
            print(f'Convergence reached at iteration {k}.')
            # Truncate the tracker arrays to the current iteration count
            grad_norms = grad_norms[:k+1]
            lambda_lagrangian_values = lambda_lagrangian_values[:k+1]
            break

        # if k % 1000 == 0:
        #     current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        #     print(f'Iteration: {k}\nTimestamp: {current_time}')

    lambda_opt = lam
    print('Fast gradient method completed.')
    elapsed_time = time.time() - start_time
    print(f'Elapsed time: {elapsed_time:.2f} seconds.')
    
    return lambda_opt, grad_norms, lambda_lagrangian_values, lipschitzConstant

def solvePrimalSubproblem(q, u, Q, mu, lam_i, lam_j, nodes_start, nodes_end, lam):
    n = len(q)
    x_star = np.zeros(n)
    
    for i in range(n):
        # Extract element Q[i,j]. 
        # Qij = Q[nodes_start[i], nodes_end[i]]
        # x_ij = -(q[i] - lam_i[i] + lam_j[i]) / (2 * (Qij + mu))

        x_ij = -(q[i] - lam_i[i] + lam_j[i]) / (2 * (Q[i, i] + mu))

        print ("\t-------------------------------------")
        print ("\tThe computed value of x_ij is", x_ij)
        print ("\tThe inflows are", lam_i[i])
        print ("\tThe outflows are", lam_j[i]) 

        # x_ij = -(q[i] - lam[i]) / (2 * (Q[i, i] + mu))
    
        # Qij = Q[nodes_start[i], nodes_end[i]]
        # x_ij = -(q[i] - lam[i]) / (2 * (Qij + mu))
    
        # Projection onto the interval [0, u[i]]
        x_star[i] = np.clip(x_ij, 0, u[i])
        print ("\tThe value stored in x_star at inner itaration", i, "is", x_star[i])
    print ("\t-------------------------------------")
    return x_star
