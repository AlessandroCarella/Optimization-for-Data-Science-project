import numpy as np
import matplotlib.pyplot as plt
from os import path

def plot_values(data, x_label, y_label, plot_title, log=False, line_style='-o', savePlot=False, plotFolder=None, xlimVal=None):
    """
    Plots data over iterations and, optionally, saves it as a PNG image (defaults to no).

    Args:
        data (list or ndarray): Data to plot.
        x_label (str): X-axis label.
        y_label (str): Y-axis label.
        plot_title (str): Plot title and filename.
        log (bool): Whether to use log scale.
        line_style (str): Style of the plot line.
        savePlot (bool): Whether to save the plot to file.
    """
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
    if xlimVal != None:
        plt.xlim(xlimVal)

    if savePlot:
        plt.savefig(path.join(plotFolder, f"{plot_title.replace(' ', '_').lower()}.png"), dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_theoretical_and_real_convergence_mu_fixed(E, f_opt, x_o_lam_opt, function_values, stepsize, plot_title='Theoretical convergence vs Actual convergence with constant mu', savePlot=False, plotFolder=None):
    """
    Plots actual vs theoretical convergence assuming constant mu.

    Args:
        E (sparse matrix): Incidence matrix.
        f_opt (float): Optimal function value.
        x_opt (ndarray): Optimal solution.
        phi_values (list): Observed phi values.
        stepsize (float): Gradient step size.
        plot_title (str): Title for the plot.
        savePlot (bool): Whether to save the plot to file.
    """
    n, _ = E.shape
    k_values = np.arange(1, len(function_values) + 1)
    theoretical_convergence = (2 * np.linalg.norm(np.zeros(n) - x_o_lam_opt) ** 2) / (stepsize * ((k_values + 1) ** 2))
    valore = np.abs(-np.array(function_values) + f_opt)

    plt.figure()
    plt.semilogy(k_values, valore, '-o', label='Actual convergence')
    plt.semilogy(k_values, theoretical_convergence, '--r', label='Theoretical convergence')
    plt.xlabel('Iterations')
    plt.ylabel(f"Convergence value: |f_opt - f_obb|")
    plt.title('Theoretical convergence vs Actual convergence')
    plt.legend()
    plt.grid(True)
    if savePlot:
        plt.savefig(path.join(plotFolder, f"{plot_title.replace(' ', '_').lower()}.png"), dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_theoretical_and_real_convergence_mu_changes(E, u, f_opt, x_o_lam_opt, function_values, plot_title='Theoretical convergence vs Actual convergence', savePlot=False, plotFolder=None):
    """
    Plots actual vs theoretical convergence under changing mu values.

    Args:
        E (sparse matrix): Incidence matrix.
        u (ndarray): Upper bounds.
        f_opt (float): Optimal objective value.
        x_opt (ndarray): Optimal solution.
        phi_values (list): Observed phi values.
        plot_title (str): Title for the plot.
        savePlot (bool): Whether to save the plot to file.
    """
    n, _ = E.shape
    k_values = np.arange(1, len(function_values) + 1)

    theoretical_convergence = 4 * np.linalg.norm(E.toarray()) * np.sqrt(0.5 * (np.linalg.norm(x_o_lam_opt - (u / 2)) ** 2)) * (np.linalg.norm(u) ** 2) / (k_values + 1)
    # valore = np.abs(-np.array(phi_values) + f_opt)
    valore = -np.array(function_values) + f_opt

    plt.figure()
    plt.semilogy(k_values, valore, '-o', label='Actual convergence')
    plt.semilogy(k_values, theoretical_convergence, '--r', label='Theoretical convergence')
    plt.xlabel('Iterations')
    plt.ylabel(f"Convergence value: |f_opt - f_obb|")
    plt.title('Theoretical convergence vs Actual convergence')
    plt.legend()
    plt.grid(True)
    if savePlot:
        plt.savefig(path.join(plotFolder, f"{plot_title.replace(' ', '_').lower()}.png"), dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

