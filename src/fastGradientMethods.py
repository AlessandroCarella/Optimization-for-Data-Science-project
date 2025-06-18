from datetime import datetime
import numpy as np

from gradientUtils import findopt, phi_lambda, computeMu, getLipschitzConstant, computeGradient

# Classic fast gradient method
def fastGradientMethod(E, q, u, b, Q, max_iter, epsilon):  
    """
    Solve the dual formulation of a quadratic program using the classical fast gradient method.

    Args:
        E (array_like or scipy.sparse matrix):  Constraint matrix of shape (n, m).
        q (array_like):                         Linear cost vector of length m.
        u (array_like):                         Upper bound vector for primal variables, length m.
        b (array_like):                         Right-hand side vector for equality constraints, length n.
        Q (array_like or scipy.sparse matrix):  Quadratic cost matrix of shape (m, m).
        max_iter (int):                         Maximum number of iterations.
        epsilon (float):                        Termination tolerance on gradient norm.

    Returns:
        converged (bool):             True if convergence criterion met before max_iter.
        lam (numpy.ndarray):          Final dual variable lambda of length m.
        grad_norms (list of float):   Norm of the dual gradient at each iteration.
        f_obbs (list of float):       Primal objective estimates at each iteration.
        phi_values (list of float):   Dual objective values at each iteration.
        x_stars (list):               List of optimal solution candidates found.
        k (int):                      Index of the last iteration performed.
        
    """
    
    # 0) Find stepsize
    mu = computeMu(u, epsilon)
    print (mu)
    lipschitzConstant = getLipschitzConstant(E, mu)
    stepSize = 1 / (lipschitzConstant + 1e-5)
    
    # Trackers initialization
    converged = False
    grad_norms = []
    f_obbs=[]
    phi_values=[]
    x_stars = []

    # 1) Variables initialization
    lam = np.zeros(E.shape[0]) 
    theta = 1.0
    v = lam.copy()

    # 2) Iteration
    for k in range(max_iter):        
        # 2.a) Find y
        y = (1 - theta) * lam + theta * v
        
        # 2.b.1) Find x_star based on y 
        x_star = findopt(Q, q, u, y, E, mu)
        
        # 2.b.2) Compute the gradient in the current point
        grad_lambda = computeGradient(E, x_star, b)
        
        # 2.b.3) Find lambda k+1
        lam_new = y + stepSize * grad_lambda

        # 2.c) Update v
        v = lam + (1/theta) * (lam_new - lam)

        # 2.d) Update lambda value
        lam = lam_new
        
        # 2.e) Update theta value
        theta = 2 / ((k+1) + 2) 

        # extra) Update trackers
        # Dual function 
        phi_val = phi_lambda(Q, q, u, E, b, mu, lam)
        phi_values.append(phi_val)  
        # Primal objective value
        f_obb = x_star.T @ Q @ x_star + q @ x_star 
        f_obbs.append(f_obb)
        # Track gradient norm
        grad_norms.append(np.linalg.norm(grad_lambda))
        # Track x_star
        x_stars.append(np.linalg.norm(x_star))
        
        # extra) Print update now and then
        if k % 1000 == 0:
            print(f'Time: {datetime.now()}, Iteration: {k}, f_obb: {f_obb}, Gradient Norm: {grad_norms[k]:.6e}, Step Size: {stepSize:.6e}, mu: {mu:.6e}, Duality Gap: {f_obb - phi_val:.6e}')

        # 3) Stopping criterion check
        if grad_norms[k] < epsilon:
            converged = True
            print(f'Convergence reached at iteration {k}.')
            break
        
    print('Fast gradient method completed.')    
    return converged, lam, grad_norms, f_obbs, phi_values, x_stars, k

# First version of the fast gradient method: using the optimal value of the objective function
def fastGradientMethodWithOpt(E, q, u, b, Q, max_iter, epsilon, f_opt):
    """
    Fast gradient method that dynamically updates smoothing parameter mu using a known optimal objective.

    Args:
        E (array_like or scipy.sparse matrix):   Constraint matrix of shape (n, m).
        q (array_like):                          Linear cost vector of length m.
        u (array_like):                          Upper bound vector for primal variables, length m.
        b (array_like):                          Right-hand side vector for equality constraints, length n.
        Q (array_like or scipy.sparse matrix):   Quadratic cost matrix of shape (m, m).
        max_iter (int):                          Maximum number of iterations.
        epsilon (float):                         Tolerance on gradient norm for convergence.
        f_opt (float):                           Known optimal value of the primal objective.

    Returns:
        converged (bool):            True if converged before max_iter.
        lam (numpy.ndarray):         Final dual variable lambda.
        grad_norms (list of float):  Norms of the dual gradient.
        f_obbs (list of float):      Primal objective estimates.
        phi_values (list of float):  Dual objective values.
        x_stars (list):              List of optimal solution candidates found.
        step_sizes (list of float):  Step sizes used each iteration.
        mu_values (list of float):   Smoothing parameters mu used each iteration.
        k (int):                     Last iteration index.
    """

    # Trackers initialization
    converged = False
    grad_norms = []
    f_obbs = []
    phi_values = []
    x_stars = []
    step_sizes = []
    mu_values = []

    # 1) Variables initialization
    lam = np.zeros(E.shape[0]) 
    theta = 1.0
    v = lam.copy()

    # extra) Mu dynamic calculation parameters
    epsilon_r = epsilon
    f_lb = f_opt # value from the solver
    R2 = np.linalg.norm(u)**2  # Max bound on ||x||^2 
    mu = 1e-3 # Placeholder initial value of mu
    
    # 2) Iteration
    for k in range(max_iter):
        # 2.a) Find y
        y = (1 - theta) * lam + theta * v

        # extra) 
        # Find phi value to find dynamic mu value
        phi_val = phi_lambda(Q, q, u, E, b, mu, lam)
        # Dynamic calculation of mu based on phi and f_opt
        mu = max(-phi_val + f_lb, epsilon_r * abs(f_lb)) / (2 * R2)

        # 2.b.1) Find x_star based on y 
        # using the new mu
        x_star = findopt(Q, q, u, y, E, mu)

        # 2.b.2) Compute the gradient in the current point
        grad_lambda = computeGradient(E, x_star, b)

        # 2.b.3) Find lambda k+1
        # extra) update step size
        stepSize = 1 / (getLipschitzConstant(E=E, mu=mu) + 1e-5)
        lam_new = y + stepSize * grad_lambda

        # 2.c) Update v
        v = lam + (1/theta) * (lam_new - lam)

        # 2.d) Update lambda value
        lam = lam_new
        
        # 2.e) Update theta value
        theta = 2 / ((k+1) + 2) 

        # extra) Update trackers
        # Dual function 
        phi_values.append(phi_val)
        # Primal objective value
        f_obb = x_star.T @ Q @ x_star + q @ x_star 
        f_obbs.append(f_obb)
        # Track gradient norm
        grad_norms.append(np.linalg.norm(grad_lambda))
        # Track x_star
        x_stars.append(np.linalg.norm(x_star))
        # Track step size
        step_sizes.append(stepSize)
        # Track value of mu
        mu_values.append(mu)

        # extra) Print update now and then
        if k % 1000 == 0:
            print(f'Time: {datetime.now()}, Iteration: {k}, f_obb: {f_obb}, Gradient Norm: {grad_norms[k]:.6e}, Step Size: {stepSize:.6e}, mu: {mu:.6e}, Duality Gap: {f_obb - phi_val:.6e}')

        # 3) Stopping criterion check
        if grad_norms[k] < epsilon:
            converged = True
            print(f'Convergence reached at iteration {k}.')
            break

    print('Fast gradient method completed.')
    return converged, lam, grad_norms, f_obbs, phi_values, x_stars, step_sizes, mu_values, k

# Second version of the fast gradient method: without the usage of the optimal value of the objective function
def fastGradientMethodWithoutOpt(E, q, u, b, Q, max_iter, epsilon):
    """
    Fast gradient method that adapts smoothing parameter mu from theoretical bound without f_opt.

    Args:
        E (array_like or scipy.sparse matrix):   Constraint matrix of shape (n, m).
        q (array_like):                          Linear cost vector of length m.
        u (array_like):                          Upper bound vector for primal variables, length m.
        b (array_like):                          Right-hand side vector for equality constraints, length n.
        Q (array_like or scipy.sparse matrix):   Quadratic cost matrix of shape (m, m).
        max_iter (int):                          Maximum number of iterations.
        epsilon (float):                         Tolerance on gradient norm for convergence.

    Returns:
        converged (bool):             True if converged before max_iter.
        lam (numpy.ndarray):          Final dual variable lambda.
        grad_norms (list of float):   Norms of dual gradients.
        f_obbs (list of float):       Primal objective estimates.
        phi_values (list of float):   Dual objective values.
        x_stars (list):               List of optimal solution candidates found.
        step_sizes (list of float):   Step sizes per iteration.
        k (int):                      Last iteration index.
    """
        
    # 0) Find theoretical mu
    theoreticalMu = computeMu(u, epsilon)

    # Trackers initialization
    converged = False
    grad_norms = []
    f_obbs = []
    phi_values = []
    x_stars = []
    step_sizes = []

    # 1) Variables initialization
    lam = np.zeros(E.shape[0]) 
    theta = 1.0
    v = lam.copy()

    # 2) Iteration
    for k in range(max_iter):
        # 2.a) Find y
        y = (1 - theta) * lam + theta * v
        
        # 2.b.1) Find x_star based on y 
        # extra) Find epsilon_mu based on k value 
        epsilon_mu = 10**(-k//1000) 
        mu = max(epsilon_mu, theoreticalMu) 
        x_star = findopt(Q, q, u, y, E, mu)
        
        # 2.b.2) Compute the gradient in the current point
        grad_lambda = computeGradient(E, x_star, b)
            
        # 2.b.3) Find lambda k+1
        # extra) update step size
        stepSize = 1 / (getLipschitzConstant(E, mu) + 1e-5)
        lam_new = y + stepSize * grad_lambda

        # 2.c) Update v
        v = lam + (1/theta) * (lam_new - lam)

        # 2.d) Update lambda value
        lam = lam_new
        
        # 2.e) Update theta value
        theta = 2 / ((k+1) + 2) 

        # extra) Update trackers
        # Dual function 
        phi_val = phi_lambda(Q, q, u, E, b, mu, lam)
        phi_values.append(phi_val)  
        # Primal objective value
        f_obb = x_star.T @ Q @ x_star + q @ x_star 
        f_obbs.append(f_obb)
        # Track gradient norm
        grad_norms.append(np.linalg.norm(grad_lambda))
        # Track x_star
        x_stars.append(np.linalg.norm(x_star))
        # Track step size
        step_sizes.append(stepSize)

        # extra) Print update now and then
        if k % 1000 == 0:
            print(f'Time: {datetime.now()}, Iteration: {k}, f_obb: {f_obb}, Gradient Norm: {grad_norms[k]:.6e}, Step Size: {stepSize:.6e}, mu: {mu:.6e}, Duality Gap: {f_obb - phi_val:.6e}')

        # 3) Stopping criterion check
        if grad_norms[k] < epsilon:
            converged = True
            print(f'Convergence reached at iteration {k}.')
            break

    print('Fast gradient method completed.')
    return converged, lam, grad_norms, f_obbs, phi_values, x_stars, step_sizes, k
