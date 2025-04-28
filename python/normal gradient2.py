#%%
from os import path
import numpy as np
import time
#%%
from getProblemData import getProblemData
from gradientUtils import computeMu, getLipschitzConstant, computeGradient
from plots import plot_theoretical_and_real_convergence, plot_values
#%%
epsilon = 1e-3; # Stopping tolerance
max_iter = 1000; # Maximum number of iterations
# Values for the generation of Q
alpha = 100;
rho = 0.3;
# normal gradient method has a step size not determined by the theory
stepSize = 1e-2
#%% md
# input files
#%%
# Problem files (absolute path for the 2 working machines) #TODO update to dynamic for files iteration
#problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/goto8_8_1.dmx";
problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/AAA.dmx";

# problemMdxFilePath = "..\instances generation\B goto\dmx\goto8_8_1.dmx";
# problemMdxFilePath = "..\instances generation\B goto\dmx\AAA.dmx";
#%% md
# problem reading
#%%
print('Loading data from:');
print(path.abspath(problemMdxFilePath));
Q, q, E, u, b = getProblemData(problemMdxFilePath, alpha, rho);
#%%
import numpy as np

def findopt(Q, q, u, lam, E, mu):
    """
    Calcola x* per il problema di ottimizzazione quadratica.

    Parametri:
    - Q, q: la matrice e il termine lineare della funzione obiettivo.
    - u: i limiti superiori per x.
    - lam: i moltiplicatori di Lagrange.
    - E: la matrice dei vincoli.
    - mu: il parametro di penalizzazione.

    Ritorno:
    - x_star: la soluzione ottimale.
    """
    # Calcolo della matrice Hessiana regolarizzata
    denom = 2 * Q + 2 * mu * np.eye(Q.shape[0])

    # Calcolo del termine del numeratore
    num = q + E.T @ lam

    # Calcolo della soluzione ottimale x*
    x_star = np.linalg.solve(denom, -num)

    # Applicazione dei vincoli di box (0 <= x <= u)
    x_star = np.clip(x_star, 0, u)

    return x_star

#%%
# prove
mu = computeMu (u, epsilon)
MMu= mu * np.identity(Q.shape[0], dtype = float)
print(Q)
print(MMu)
print(Q+MMu)
#%%
from scipy.optimize import minimize_scalar

def line_search(lam, grad, gamma_max, func):
    """
    Esegue una line search per trovare il passo ottimale lungo la direzione del gradiente
    usando la massimizzazione della funzione duale.

    Parametri:
    - lam: vettore dei moltiplicatori di Lagrange lambda
    - grad: gradiente calcolato
    - gamma_max: massimo valore di gamma
    - func: funzione da massimizzare

    Ritorna:
    - lam_new: nuovo vettore lambda dopo l'aggiornamento
    - gamma: passo ottimale
    """
    def fun(gamma):
        lam_new = lam + gamma * grad
        return -func(lam_new)  # Minimizzare la funzione negativa per ottenere la massimizzazione

    #res = minimize_scalar(fun, bounds=(0, gamma_max), method='bounded')
    res = minimize_scalar(fun)

    gamma = res.x
    lam_new = lam + gamma * grad

    return lam_new, gamma

#%%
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
    grad_x = q + E.T @ lam  # (q - Eᵗλ)

    # Calcola termini per i diversi casi
    term_over = ((Q_diag + mu) * u + grad_x) * u
    term_mid  = -(grad_x**2) / (4 * (Q_diag + mu))

    # Maschere
    mask_over = x_star >= u
    mask_mid  = (x_star > 0) & (x_star < u)

    # Aggiungi i contributi
    phi += term_over[mask_over].sum()
    phi += term_mid[mask_mid].sum()

    return phi

#%%
def GradientMethod(E, q, u, b, Q, max_iter, epsilon):
    print('Initializing gradient method.')
    print ("The E matrix is:\n", E.todense())
    print ("The Q matrix is:\n", Q.todense())
    print ("The q vector is:\n", q)
    print ("The u vector is:\n", u)
    print ("The b vector is:\n", b)

    mu = computeMu(u, epsilon)
    # lipschitzConstant = getLipschitzConstant(E, mu)
    
    start_time = time.time()  # Start timer

    n, _ = E.shape

    # Trackers initialization
    grad_norms = np.zeros(max_iter)
    f_obbs=[]
    phi_values=[]
    duality_gaps = []
    # Variables initialization
    # lam = np.zeros(n)  # "lambda" is a reserved word in Python, so "lam" is used
    lam = np.zeros(n)   
    print ("Initially lambda is set to", lam)


    for k in range(max_iter):
        print (f"\n--------------------iteration {k}-----------------------")

        #print ("Remember, the value of u is", u)
        x_star = findopt(Q, q, u, lam, E, mu)
        #print ("The final value of x* is", x_star)
        grad_lambda = computeGradient(E, x_star, b)
        #print ("Gradient value at iteration", k, "is", grad_lambda)
    
        #lam_new = lam + stepSize * grad_lambda
        # lam_new, gamma = line_search(lam, grad_lambda, 1, lambda x: findopt(q, u, x, E, mu)) Da problemi perche findopt mi restituisce un vettore, voglio uno scalare
        lam_new, gamma = line_search(lam, grad_lambda, 1000000, lambda l: phi_lambda(Q, q, u, E, b, mu, l))
        #print ("Lambda value at iteration", k, "is", lam_new)

        # Update lambda and theta for next iteration
        lam = lam_new

        # Update trackers
        grad_norms[k] = np.linalg.norm(grad_lambda)
        print ("The value of the norm of the gradient at iteration", k, "is", grad_norms[k])
        f_obb= x_star.T @ Q @ x_star + q @ x_star + lam @ (E @ x_star - b) + mu * np.linalg.norm(x_star)**2
        print("The value of the objective function at iteration", k, "is", f_obb)
        phi_val = phi_lambda(Q, q, u, E, b, mu, lam)
        print("The value of the dual function φ(λ) at iteration", k, "is", phi_val)
        gap = f_obb - phi_val
        
        
        duality_gaps.append(gap)
        
        f_obbs.append(f_obb)
        phi_values.append(phi_val)

        # Stopping criterion check
        if grad_norms[k] < epsilon:
            print(f'Convergence reached at iteration {k}.')
            # Truncate the tracker arrays to the current iteration count
            grad_norms = grad_norms[:k+1]
            break
            
        # if k % 1000 == 0:
        #     current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        #     print(f'Iteration: {k}\nTimestamp: {current_time}')

    lambda_opt = lam
    print('Fast gradient method completed.')
    elapsed_time = time.time() - start_time
    print(f'Elapsed time: {elapsed_time:.2f} seconds.')
    
    return lambda_opt, grad_norms, f_obbs, phi_values, duality_gaps
#%%
lambda_opts, grad_normss, f_obbsss, phi_valuess, duality_gapss = GradientMethod(E, q, u, b, Q, max_iter, epsilon)
#%%
plot_values(grad_normss, 'Iteration', 'Norm of Gradient', 'Norm of Gradient over Iterations');
#%%
plot_values(phi_valuess, 'Iteration', 'phi', 'phi over Iterations ');
#%%
plot_values(f_obbsss, 'Iteration', 'f obbiettivo', 'f obbiettivo over Iterations ');
#%%
# Calcolo e salvataggio del duality gap
duality_gap = []
min_gap = float('inf')  # Impostiamo un valore iniziale molto grande
min_iter = -1  # Iterazione in cui si raggiunge il minimo

for i in range(len(f_obbsss)): 
    gap = f_obbsss[i] - phi_valuess[i]
    duality_gap.append(gap)

    # Trova il minimo del gap e la relativa iterazione
    if gap < min_gap:
        min_gap = gap
        min_iter = i

    # Stampiamo il gap per ogni iterazione
    print(f"Iterazione {i}: f(x*) = {f_obbsss[i]:.6f}, φ(λ) = {phi_valuess[i]:.6f}, gap = {gap:.6e}")

# Plot del duality gap
plot_values(duality_gap, 'Iteration', 'Duality Gap', 'Duality Gap over Iterations')

# Stampa il minimo del duality gap e la sua iterazione
print(f"\nIl minimo del duality gap è {min_gap:.6e}, raggiunto all'iterazione {min_iter}.")

#%%
