import numpy as np
from scipy.sparse.linalg import svds

def findopt(Q, q, u, lam, E, mu):
    """
    Solves the regularized quadratic optimization problem with box constraints.

    Args:
        Q (ndarray): Quadratic coefficient matrix.
        q (ndarray): Linear coefficient vector.
        u (ndarray): Upper bounds for box constraints.
        lam (ndarray): Lagrange multipliers.
        E (sparse matrix): Constraint matrix.
        mu (float): Regularization parameter.

    Returns:
        ndarray: Optimal solution x*.
    """
    # Compute the regularized Hessian matrix
    denom = 2 * Q + 2 * mu * np.eye(Q.shape[0])

    # Compute the numerator term
    num = q + E.T @ lam

    # Solve the linear system for x*
    x_star = np.linalg.solve(denom, -num)

    # Apply box constraints (0 <= x <= u)
    x_star = np.clip(x_star, 0, u)

    return x_star

def phi_lambda(Q, q, u, E, b, mu, lam):
    """
    Computes the smoothed dual function φ(λ).

    φ(λ) = -λᵗb + Σ over cases based on x*

    Args:
        Q (sparse matrix): Quadratic matrix.
        q (ndarray): Linear cost vector.
        u (ndarray): Upper bounds.
        E (sparse matrix): Constraint matrix.
        b (ndarray): RHS of constraints.
        mu (float): Smoothing parameter.
        lam (ndarray): Lagrange multipliers.

    Returns:
        float: Value of φ(λ).
    """
    x_star = findopt(Q, q, u, lam, E, mu)
    phi = -np.dot(lam, b)
    Q_diag = np.array(Q.diagonal()).flatten()
    grad_x = q + E.T @ lam

    term_over = ((Q_diag + mu) * u + grad_x) * u
    term_mid  = -(grad_x**2) / (4 * (Q_diag + mu))

    mask_over = x_star >= u
    mask_mid  = (x_star > 0) & (x_star < u)

    phi += term_over[mask_over].sum()
    phi += term_mid[mask_mid].sum()

    return phi

def computeMu(u, epsilon):
    """
    Computes the smoothing parameter mu based on epsilon and vector u.

    Args:
        u (ndarray): Upper bounds.
        epsilon (float): Desired precision.

    Returns:
        float: Computed mu.
    """
    K = np.linalg.norm(u, 2) ** 2
    return epsilon / (2 * K)

def getLipschitzConstant(E, mu):
    """
    Computes the Lipschitz constant of the gradient of the smoothed dual function.

    Args:
        E (sparse matrix): Constraint matrix.
        mu (float): Regularization parameter.

    Returns:
        float: Lipschitz constant.
    """
    sigma_max = svds(E, k=1, return_singular_vectors=False)[0]
    return (sigma_max ** 2) / mu

def findIndexesForLamiff(q, E):
    """
    Finds the start and end node indices for each arc (based on E's column structure).

    Args:
        q (ndarray): Cost vector (used to infer number of arcs).
        E (sparse matrix): Incidence matrix.

    Returns:
        tuple: (nodes_start, nodes_end), arrays of start and end indices for each arc.
    """
    n_cols = len(q)
    nodes_start = np.zeros(n_cols, dtype=int)
    nodes_end = np.zeros(n_cols, dtype=int)

    for i in range(n_cols):
        col = E.getcol(i).toarray().flatten()

        # Outgoing node
        start_indices = np.where(col == 1)[0]
        nodes_start[i] = start_indices[0]

        # Incoming node
        end_indices = np.where(col == -1)[0]
        nodes_end[i] = end_indices[0]

    return nodes_start, nodes_end

def computeGradient(E, x_star, b):
    """
    Computes the gradient of the dual function with respect to lambda.

    Args:
        E (sparse matrix): Incidence matrix.
        x_star (ndarray): Primal solution vector.
        b (ndarray): RHS of equality constraints.

    Returns:
        ndarray: Gradient with respect to lambda.
    """
    grad_lambda = -b + E @ x_star
    return grad_lambda
