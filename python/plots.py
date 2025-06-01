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
    plt.savefig(f"{plot_title.replace(' ', '_').lower()}.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_theoretical_and_real_convergence_mu_fixed(E, lambda_opt, phi_values, stepsize, plot_title='Theoretical convergence vs Actual convergence with constant mu'):
    n, _ = E.shape
    k_values = np.arange(1, len(phi_values) + 1)
    theoretical_convergence = (2 * np.linalg.norm(np.zeros(n) - lambda_opt) ** 2) / (stepsize * ((k_values + 1) ** 2))
    phi_values = np.array(phi_values)
    valore = -phi_values + 277.91897889792915

    plt.figure()
    plt.semilogy(k_values, valore, '-o', label='Actual convergence')
    plt.semilogy(k_values, theoretical_convergence, '--r', label='Theoretical convergence')

    plt.xlabel('Iterations')
    plt.ylabel("- phi_val - 277.91897889792915")
    plt.title('Theoretical convergence vs Actual convergence')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_title.replace(' ', '_').lower()}.png", dpi=300, bbox_inches='tight')
    plt.show()



# da definire ancora
def plot_theoretical_and_real_convergence_mu_changes(E, lambda_opt, phi_values, stepsize, plot_title='Theoretical convergence vs Actual convergence with mu changes'):
    n, _ = E.shape
    k_values = np.arange(1, len(phi_values) + 1)
    theoretical_convergence = (2 * np.linalg.norm(np.zeros(n) - lambda_opt) ** 2) / (stepsize * ((k_values + 1) ** 2))
    phi_values = np.array(phi_values)
    valore = -phi_values + 277.91897889792915

    plt.figure()
    plt.semilogy(k_values, valore, '-o', label='Actual convergence')
    plt.semilogy(k_values, theoretical_convergence, '--r', label='Theoretical convergence')

    plt.xlabel('Iterations')
    plt.ylabel("- phi_val - 277.91897889792915")
    plt.title('Theoretical convergence vs Actual convergence')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_title.replace(' ', '_').lower()}.png", dpi=300, bbox_inches='tight')
    plt.show()

