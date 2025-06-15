import numpy as np
import random
import scipy.sparse as sp

def getProblemData(problemMdxFilePath, alpha, rho, seed=42):
    """
    Reads problem data from a DMX file and constructs matrices for optimization.

    Args:
        problemMdxFilePath (str): Path to the .dmx file.
        alpha (float): Scaling parameter for Q generation.
        rho (float): Fraction of diagonal elements of Q to zero out.
        seed (int): Random seed.

    Returns:
        tuple: (Q, q, E, u, b) problem data.
    """
    random.seed(seed)
    np.random.seed(seed)

    numberOfNodes, numberOfArcs, u, b, q, from_, to_ = readDmx(problemMdxFilePath)
    E = build_incidence_matrix(from_, to_, numberOfNodes, numberOfArcs)
    Q = generateQ(alpha, u, q, numberOfArcs, rho)

    return Q, q, E, u, b

def generateQ(alpha, u, q, matrixDimension, rho):
    """
    Generates a diagonal matrix Q with some zero entries, based on input parameters.

    Args:
        alpha (float): Weight factor for diagonal entries.
        u (ndarray): Upper bound vector.
        q (ndarray): Cost vector.
        matrixDimension (int): Size of matrix.
        rho (float): Fraction of diagonal elements set to zero.

    Returns:
        sparse matrix: Diagonal matrix Q.
    """
    Q_diag = []
    for i in range(matrixDimension):
        if u[i] == 0 or np.isnan(u[i]) or np.isnan(q[i]) or np.isinf(u[i]) or np.isinf(q[i]):
            Q_i = 0
        else:
            bound = q[i] / u[i] * alpha
            Q_i = 0 if np.isnan(bound) or np.isinf(bound) else abs(random.uniform(-bound, bound))
        Q_diag.append(Q_i)

    Q = sp.lil_matrix((matrixDimension, matrixDimension))
    for i in range(matrixDimension):
        Q[i, i] = Q_diag[i]

    zeroEntrancesNumber = int(rho * matrixDimension)
    zeroIndexes = np.random.choice(matrixDimension, zeroEntrancesNumber, replace=False)

    for idx in zeroIndexes:
        Q[idx, idx] = 0

    return Q.tocsr()

def build_incidence_matrix(from_, to_, nodes_number, arcs_number):
    """
    Builds the incidence matrix E for a graph.

    Args:
        from_ (list): Start nodes.
        to_ (list): End nodes.
        nodes_number (int): Number of nodes.
        arcs_number (int): Number of arcs.

    Returns:
        sparse matrix: Incidence matrix.
    """
    E = sp.lil_matrix((nodes_number, arcs_number))
    for j in range(arcs_number):
        E[from_[j] - 1, j] = 1
        E[to_[j] - 1, j] = -1
    return E.tocsr()

def readDmx(filePath):
    """
    Parses a .dmx problem file and extracts network data.

    Args:
        filePath (str): Path to .dmx file.

    Returns:
        tuple: (numberOfNodes, numberOfArcs, u, b, q, from_, to_)
    """
    numberOfNodes = 0
    numberOfArcs = 0
    u, b, q, from_, to_ = [], [], [], [], []
    edges = []

    with open(filePath, 'r') as file:
        for line in file:
            parts = line.split()
            if len(parts) > 0:
                if parts[0] == 'p':
                    numberOfNodes = int(parts[2])
                    numberOfArcs = int(parts[3])
                    b = [0] * numberOfNodes
                elif parts[0] == 'n':
                    nodeID = int(parts[1])
                    supply = int(parts[2])
                    b[nodeID - 1] = supply
                elif parts[0] == 'a':
                    from_node = int(parts[1])
                    to_node = int(parts[2])
                    max_capacity = int(parts[4])
                    cost = int(parts[5])
                    from_.append(from_node)
                    to_.append(to_node)
                    u.append(max_capacity)
                    q.append(cost)
                    edges.append((from_node , to_node))

    return numberOfNodes, numberOfArcs, np.array(u), np.array(b), np.array(q), from_, to_
