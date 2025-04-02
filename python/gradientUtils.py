#computeGradient, computeLagrangian
import numpy as np
from scipy.sparse.linalg import svds

def computeMu(u, epsilon):
    K = np.linalg.norm(u, 2) ** 2
    return epsilon / (2 * K)

def getLipschitzConstant(E, mu):
    sigma_max = svds(E, k=1, return_singular_vectors=False)[0]
    
    return (sigma_max ** 2) / mu

def findIndexesForLamiff(q, E):
    # For each column i of E, find the row index where the value is 1 (outgoing)
    # and the row index where the value is -1 (incoming).
    n_cols = len(q)
    nodes_start = np.zeros(n_cols, dtype=int)
    nodes_end = np.zeros(n_cols, dtype=int)
    
    # Loop over each column of E
    for i in range(n_cols):
        # Convert the i-th column to a dense array for searching.
        col = E.getcol(i).toarray().flatten()
    
        # Outgoing node
        start_indices = np.where(col == 1)[0]
        nodes_start[i] = start_indices[0]
        
        # Incoming node
        end_indices = np.where(col == -1)[0]
        nodes_end[i] = end_indices[0]
    
    return nodes_start, nodes_end

def computeGradient(E, x_star, b):
    # Using the sparse matrix E for the multiplication.
    grad_lambda = E.dot(x_star) - b
    return grad_lambda

def computeLagrangian(Q, x_star, b, u, q, mu, lam_i, lam_j, lam, nodes_start=[], nodes_end=[]):
    L_mu = -np.dot(lam, b)
    
    n = len(q)
    for i in range(n):
        if x_star[i] < 0:
            continue
        
        elif x_star[i] > u[i]:
            # Qij = Q[nodes_start[i], nodes_end[i]]
            # L_mu += ((Qij + mu) * u[i] + (q[i] - lam_i[i] + lam_j[i])) * u[i]
            
            L_mu += ((Q[i, i] + mu) * u[i] + (q[i] - lam_i[i] + lam_j[i])) * u[i]
        
            # L_mu += ((Q[i, i] + mu) * u[i] + (q[i] - lam[i])) * u[i]
            
            # Qij = Q[nodes_start[i], nodes_end[i]]
            # L_mu += ((Qij + mu) * u[i] + (q[i] - lam[i])) * u[i]
            
        else:
            # Qij = Q[nodes_start[i], nodes_end[i]]
            # L_mu += -((q[i] - lam_i[i] + lam_j[i]) ** 2) / (4 * (Qij + mu))
    
            L_mu += -((q[i] - lam_i[i] + lam_j[i]) ** 2) / (4 * (Q[i,i] + mu))

            # L_mu += -((q[i] - lam[i]) ** 2) / (4 * (Q[i,i] + mu))

            # Qij = Q[nodes_start[i], nodes_end[i]]
            # L_mu += -((q[i] - lam[i]) ** 2) / (4 * (Qij + mu))

    return L_mu
