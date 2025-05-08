#computeGradient, computeLagrangian
import numpy as np
from scipy.sparse.linalg import svds

"""
def findopt(q, u, lam, E, mu):  
    # twoQ = 2*Q
    # twoMuId = 2 * mu * np.identity(Q.shape[0], dtype = float)
    # denom = twoQ + twoMuId

    print ("\t---------------------------------")
    print ("\tIn find opt")    
    print ("\tThe denominator value is", 2*mu)

    lamda_E_prod = E.T.dot(lam)
    
    nom = -lamda_E_prod - q
    print ("\tThe nominator value is", nom)

    x_star = nom/(2*mu)
    print ("\tThe found x* is", x_star)
    print ("\t---------------------------------")

    # x_star = (E.T.dot(lam) + q) / (2*mu)
    return np.clip(x_star, 0, u)
"""
"""
@DeprecationWarning
# old findopt in fast gradient method
def findopt(q, u, Q, mu, lam_i, lam_j, nodes_start, nodes_end, lam):
    print ("\t-------------------------------------")
    print ("\tRemember, the value of q is", q)
    diag_Q = Q.diagonal()
    print ("\tRemember, the diagonal of Q is", diag_Q)
    
    print ("\tThe inflows at this iteration are", lam_i)
    print ("\tThe outflows at this iteration are", lam_j) 
    
    numer = -(q - lam_i + lam_j)
    print ("\tThe computed nominator is", numer)

    denom = 2.0 * (diag_Q + mu)
    print ("\tThe computed denominator is", denom)

    x_star = numer / denom
    print ("\tSo the value of x_star is", x_star)
    x_star = np.clip(x_star, 0.0, u)
    print ("\tBut the value actually stored in x_star is", x_star)
    return x_star
"""

def computeMu(u, epsilon):
    K = np.linalg.norm(u, 2) ** 2
    return epsilon / (2 * K)

def getLipschitzConstant(E, mu):
    sigma_max = svds(E, k=1, return_singular_vectors=False)[0]
    E_norm = np.linalg.norm(E, 2)
    return (E_norm ** 2) / mu

#secondo me non ci serve piu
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
    grad_lambda = -b + E @ x_star
    return grad_lambda


def phi_lambda(Q, q, u, E, b, mu, lam):
    """
    Calcola la funzione φ(λ) come definita:
    φ(λ) = -λᵗb + sommatoria in tre casi basata sui valori di x*

    Parametri:
    - Q, q, u: dati del problema
    - E, b: vincoli lineari
    - mu: parametro di penalizzazione
    - lam: moltiplicatori di Lagrange

    Ritorna:
    - valore scalare di φ(λ)
    """
    # Calcola x*
    x_star = findopt(Q, q, u, lam, E, mu)

    # Parte costante
    phi = -np.dot(lam, b)

    # Diagonale di Q
    Q_diag = np.array(Q.diagonal()).flatten()

    # Gradiente della lagrangiana
    grad = q + E.T @ lam  # (q - Eᵗλ)

    # Calcola termini per i diversi casi
    term_over = ((Q_diag + mu) * u + grad) * u
    term_mid = -(grad ** 2) / (4 * (Q_diag + mu))

    # Maschere
    mask_over = x_star >= u
    mask_mid = (x_star > 0) & (x_star < u)

    # Aggiungi i contributi
    phi += term_over[mask_over].sum()
    phi += term_mid[mask_mid].sum()

    return phi

'''
@DeprecationWarning
def computeLagrangian(Q, x_star, b, u, q, mu, E, lam_i, lam_j, lam, nodes_start=None, nodes_end=None):
    L_mu = -np.dot(lam, b)

    Q_diag = Q.diagonal()

    grad = q + E.T.dot(lam)

    # pre‑compute both “over‑upper” and “interior” terms
    term_over = ((Q_diag + mu) * u + grad) * u
    term_mid  = -(grad**2) / (4 * (Q_diag + mu))

    # build masks
    mask_over = x_star > u
    mask_mid  = (x_star >= 0) & (x_star <= u)

    # sum up only the entries that apply
    L_mu += term_over[mask_over].sum()
    L_mu += term_mid[mask_mid].sum()

    return L_mu
'''

"""
@DeprecationWarning
# old version with iterations isntead of vectorization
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
"""
