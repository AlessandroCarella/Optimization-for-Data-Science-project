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
max_iter = 5000; # Maximum number of iterations
# Values for the generation of Q
alpha = 100;
rho = 0.3;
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
mu = computeMu (u, epsilon)
MMu= mu * np.identity(Q.shape[0], dtype = float)
print(Q)
print(MMu)
print(Q+MMu)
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
    grad_x = q + E.T @ lam  # (q + Eᵗλ)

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
import scipy
from scipy.optimize  import line_search

def f_lambda(lam):
    return phi_lambda(Q, q, u, E, b, mu, lam)

def grad_f_lambda(lam):
    x_star = findopt(Q, q, u, lam, E, mu)
    return E @ x_star - b
#%%
def armijo_wolfe_line_search(phi, grad_phi, x, d, 
                              alpha_max=1.0, m1=1e-4, m2=0.9, 
                              alpha_min=1e-8, reduction_factor=0.5, max_iter=50):
    """
    Line search secondo Armijo-Wolfe conditions.
    """
    alpha = alpha_max
    phi_x = phi(x)
    grad_phi_x = grad_phi(x)
    phi_prime_0 = np.dot(grad_phi_x, d)

    for _ in range(max_iter):
        x_new = x + alpha * d
        phi_x_new = phi(x_new)
        grad_phi_x_new = grad_phi(x_new)

        armijo_ok = phi_x_new >= phi_x + m1 * alpha * phi_prime_0
        wolfe_ok = np.dot(grad_phi_x_new, d) <= m2 * phi_prime_0

        if armijo_ok and wolfe_ok:
            return alpha

        alpha *= reduction_factor

        if alpha < alpha_min:
            break

    # Se non ha trovato niente ritorna qualcosa di molto piccolo
    return alpha_min

#%%
def GradientMethod(E, q, u, b, Q, max_iter, epsilon):
    print('Initializing gradient method.')
    print ("The E matrix is:\n", E.todense())
    print ("The Q matrix is:\n", Q.todense())
    print ("The q vector is:\n", q)
    print ("The u vector is:\n", u)
    print ("The b vector is:\n", b)

    mu = computeMu(u, epsilon)
    lipschitzConstant = getLipschitzConstant(E, mu)
    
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

        print ("Remember, the value of u is", u)
        x_star = findopt(Q, q, u, lam, E, mu)
        print ("The final value of x* is", x_star)
        grad_lambda = computeGradient(E, x_star, b)
        print ("Gradient value at iteration", k, "is", grad_lambda)
    
        #lam_new = lam + stepSize * grad_lambda
        d = grad_lambda
        
        # Calcola passo gamma usando line search
        gamma = armijo_wolfe_line_search(f_lambda, grad_f_lambda, lam, d)

        # Aggiorna λ
        lam_new = lam + gamma * d
        

        print ("Lambda value at iteration", k, "is", lam_new)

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
        phi_values.append(phi_lambda(Q, q, u, E, b, mu, lam))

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
plot_values(f_obbsss, 'Iteration', 'f obbiettivo', 'f obbiettivo over Iterations ');
#%%
