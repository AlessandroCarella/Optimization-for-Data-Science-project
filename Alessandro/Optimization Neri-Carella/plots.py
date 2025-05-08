import numpy as np
import matplotlib.pyplot as plt

def plot_values(data, x_label, y_label, plot_title, log=False, line_style='-o'):
    x_values = np.arange(1, len(data) + 1)
    plt.figure()
    if log:
        plt.semilogy(x_values, data, line_style)
    else:
        plt.plot(x_values, data, line_style)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(plot_title)
    plt.grid(True)
    plt.show()

def plot_theoretical_and_real_convergence(E, lambda_opt, grad_norms, lipschitz_constant, max_iter):
    n, _ = E.shape
    k_values = np.arange(1, len(grad_norms) + 1)
    theoretical_convergence = (2 * np.linalg.norm(np.zeros(n) - lambda_opt) ** 2) / (1 / lipschitz_constant * (k_values + 1) ** 2)
    
    plt.figure()
    plt.semilogy(k_values, grad_norms, '-o', label='Actual convergence')
    plt.semilogy(k_values, theoretical_convergence, '--r', label='Theoretical convergence')
    plt.xlabel('Iterations')
    plt.ylabel("Gradient's norm")
    plt.title('Theoretical convergence vs Actual convergence')
    plt.legend()
    plt.grid(True)
    plt.show()
