import cvxpy as cp

def solver (Q, q, E, u, b):
    """
    Solve a bound-constrained quadratic program with linear equality constraints.

    The problem solved is:
        minimize    (1/2) xᵀ Q x + qᵀ x
        subject to  E x = b,
                    0 ≤ x ≤ u

    Args:
        Q (array_like or scipy.sparse matrix):      Symmetric positive-semidefinite matrix of shape (m, m)
                                                    defining the quadratic term.

        q (array_like):                             Cost vector of length m.
        E (array_like or scipy.sparse matrix):      Constraint matrix of shape (n, m) for the linear equalities.
        u (array_like):                             Upper‐bound vector of length m.
        b (array_like):                             Right‐hand side vector of length n
                                                    for the equality constraints.

    Returns:
        prob (cvxpy.Problem):     The CVXPY Problem object after solving.
        x_opt (numpy.ndarray):    The optimal solution vector of length n, or None if the solver did not find a solution.
    """
    
    # Decision variable
    x = cp.Variable(E.shape[1])

    # Objective: x'Qx + qx
    objective = cp.quad_form(x, Q) + q @ x

    # Constraints
    constraints = [
        E @ x == b,
        x >= 0,
        x <= u
    ]

    # Problem definition
    prob = cp.Problem(cp.Minimize(objective), constraints)
    
    # Solve the problem
    prob.solve(solver=cp.SCS, )

    return prob, x.value