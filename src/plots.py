import numpy as np
import matplotlib.pyplot as plt
from os import path
import pickle
import numpy as np

from getProblemData import getProblemData
from gradientUtils import getLipschitzConstant, computeMu

def plot_values(data, x_label, y_label, plot_title, log=False, line_style='-o', savePlot=False, plotFolder=None, xlimVal=None):
    """
    Plots data over iterations and, optionally, saves it as a PNG image (defaults to no).

    Args:
        data (list or ndarray):         Data to plot.
        x_label (str):                  X-axis label.
        y_label (str):                  Y-axis label.
        plot_title (str):               Plot title and filename.
        log (bool):                     Whether to use log scale.
        line_style (str):               Style of the plot line.
        savePlot (bool):                Whether to save the plot to file.
        plotFolder (str):               Path to the folder where the plot will be saved.
        xlimVal (tuple, optional):      Limits for the x-axis. If None, no limits are set.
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
        E (array_like or scipy.sparse matrix):              Incidence matrix.
        f_opt (float):                                      Optimal function value.
        x_o_lam_opt (ndarray):                              Optimal solution found by the method or the solver.
        function_values (list):                             Observed phi values.
        stepsize (float):                                   Gradient step size.
        plot_title (str):                                   Title for the plot.
        savePlot (bool):                                    Whether to save the plot to file.
        plotFolder (str):                                   Path to the folder where the plot will be saved.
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
    Plots actual vs theoretical convergence assuming constant mu.

    Args:
        E (array_like or scipy.sparse matrix):              Incidence matrix.
        u (ndarray):                                        Upper bounds.
        f_opt (float):                                      Optimal function value.
        x_o_lam_opt (ndarray):                              Optimal solution found by the method or the solver.
        function_values (list):                             Observed phi values.
        stepsize (float):                                   Gradient step size.
        plot_title (str):                                   Title for the plot.
        savePlot (bool):                                    Whether to save the plot to file.
        plotFolder (str):                                   Path to the folder where the plot will be saved.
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


# Problem loading variables
max_iter = 300000 # Maximum number of iterations
epsilon = 1e-3 # Stopping tolerance
# Values for the generation of Q
alpha = 100
rho = 0.3

savePlot = True

###########################################################################
############################# SMALL MATRIX ################################
###########################################################################

# Load problems instances
problemMdxFilePathSmall = "instances generation\AAA.dmx"
QSmall, qSmall, ESmall, uSmall, bSmall = getProblemData(problemMdxFilePathSmall, alpha, rho)

# Load solver results
with open ("results\\" + path.basename(problemMdxFilePathSmall) + " solver results.pkl", "rb") as f:
    solverResult = pickle.load(f)
    x_optSmall = solverResult["x_opt"]
    f_optSmall = solverResult["f_opt"]

# Load custom fast gradient runs
with open (r"results\fast gradient classic\\AAA.dmx\\AAA.dmx saveData.pkl", "rb") as f:
    runPickleClassicSmall = pickle.load(f) 
with open (r"results\fast gradient with opt\\AAA.dmx\\AAA.dmx saveData.pkl", "rb") as f:
    runPickleWithOptSmall = pickle.load(f) 
with open (r"results\fast gradient without opt\\AAA.dmx\\AAA.dmx saveData.pkl", "rb") as f:
    runPickleWithoutOptSmall = pickle.load(f)

# runPickleClassicSmall
plotFolder = path.join("results", "fast gradient classic", path.basename(problemMdxFilePathSmall))

plot_values(runPickleClassicSmall["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleClassicSmall["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleClassicSmall["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleClassicSmall["f_obbss"]))*f_optSmall
plot_values(
    data = (np.abs(runPickleClassicSmall["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot, 
    plotFolder=plotFolder,
    log=True,
)

plot_theoretical_and_real_convergence_mu_fixed(
    E=ESmall,
    f_opt=f_optSmall,
    x_o_lam_opt=runPickleClassicSmall["lambda_opt"],
    function_values=runPickleClassicSmall["f_obbss"],
    stepsize=1 / (getLipschitzConstant(ESmall, computeMu(uSmall, epsilon)) + 1e-5), 
    savePlot=savePlot,
    plotFolder=plotFolder
)

# runPickleWithOptSmall plots
plotFolder = path.join("results", "fast gradient with opt", path.basename(problemMdxFilePathSmall))

plot_values(runPickleWithOptSmall["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptSmall["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptSmall["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptSmall["x_stars"], 'Iteration', 'Gap', 'Gap over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleWithOptSmall["f_obbss"]))*f_optSmall
plot_values(
    data = (np.abs(runPickleWithOptSmall["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot, 
    plotFolder=plotFolder,
    log=True,
)
plot_theoretical_and_real_convergence_mu_changes(
    E=ESmall,
    u=uSmall,
    f_opt=f_optSmall,
    x_o_lam_opt=runPickleWithOptSmall["lambda_opt"],
    function_values=runPickleWithOptSmall["f_obbss"],
    savePlot=savePlot,
    plotFolder=plotFolder
)

# runPickleWithoutOptSmall
plotFolder = path.join("results", "fast gradient without opt", path.basename(problemMdxFilePathSmall))

plot_values(runPickleWithoutOptSmall["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptSmall["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptSmall["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptSmall["x_stars"], 'Iteration', 'Gap', 'Gap over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleWithoutOptSmall["f_obbss"]))*f_optSmall
plot_values(
    data = (np.abs(runPickleWithoutOptSmall["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot, 
    plotFolder=plotFolder,
    log=True,
)
plot_theoretical_and_real_convergence_mu_changes(
    E=ESmall,
    u=uSmall,
    f_opt=f_optSmall,
    x_o_lam_opt=runPickleWithoutOptSmall["lambda_opt"],
    function_values=runPickleWithoutOptSmall["f_obbss"],
    savePlot=savePlot,
    plotFolder=plotFolder
)

###########################################################################
############################### BIG MATRIX ################################
###########################################################################

# Load problems instances
problemMdxFilePathBig = r"instances generation\\rmfgen\dmx\\4-4-500.dmx"
QBig, qBig, EBig, uBig, bBig = getProblemData(problemMdxFilePathBig, alpha, rho)

# Load solver results
with open ("results\\" + path.basename(problemMdxFilePathBig) + " solver results.pkl", "rb") as f:
    solverResult = pickle.load(f)
    x_optBig = solverResult["x_opt"]
    f_optBig = solverResult["f_opt"]

# Load custom fast gradient runs
with open (r"results\fast gradient classic\\4-4-500.dmx\\4-4-500.dmx saveData.pkl", "rb") as f:
    runPickleClassicBig = pickle.load(f)

with open (r"results\fast gradient with opt\\4-4-500.dmx\\4-4-500.dmx saveData.pkl", "rb") as f:
    runPickleWithOptBig = pickle.load(f)

with open (r"results\fast gradient without opt\\4-4-500.dmx\\4-4-500.dmx saveData.pkl", "rb") as f:
    runPickleWithoutOptBig = pickle.load(f)


# runPickleClassicBig
plotFolder = path.join("results", "fast gradient classic", path.basename(problemMdxFilePathBig))

plot_values(runPickleClassicBig["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleClassicBig["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleClassicBig["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleClassicBig["f_obbss"]))*f_optBig
plot_values(
    data = (np.abs(runPickleClassicBig["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot, 
    plotFolder=plotFolder,
    log=True,
)
plot_theoretical_and_real_convergence_mu_fixed(
    E=EBig,
    f_opt=f_optBig,
    x_o_lam_opt=x_optBig,
    function_values=runPickleClassicBig["f_obbss"],
    stepsize=1 / (getLipschitzConstant(EBig, computeMu(uBig, epsilon)) + 1e-5), 
    savePlot=savePlot,
    plotFolder=plotFolder
)

# runPickleWithOptBig plots
plotFolder = path.join("results", "fast gradient with opt", path.basename(problemMdxFilePathBig))

plot_values(runPickleWithOptBig["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptBig["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptBig["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithOptBig["x_stars"], 'Iteration', 'Gap', 'Gap over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleWithOptBig["f_obbss"]))*f_optBig
plot_values(
    data = (np.abs(runPickleWithOptBig["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot, 
    plotFolder=plotFolder,
    log=True,
)
plot_theoretical_and_real_convergence_mu_changes(
    E=EBig,
    u=uBig,
    f_opt=f_optBig,
    x_o_lam_opt=x_optBig,
    function_values=runPickleWithOptBig["f_obbss"],
    savePlot=savePlot,
    plotFolder=plotFolder
)

# runPickleWithoutOptBig
plotFolder = path.join("results", "fast gradient without opt", path.basename(problemMdxFilePathBig))

plot_values(runPickleWithoutOptBig["grad_norms"], 'Iteration', 'Norm of Gradient', 'Norm of Gradient over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptBig["f_obbss"], 'Iteration', 'Objective function', 'Objective function over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptBig["phi_values"], 'Iteration', 'Phi', 'Phi over iterations', savePlot=savePlot, plotFolder=plotFolder)

plot_values(runPickleWithoutOptBig["x_stars"], 'Iteration', 'Gap', 'Gap over iterations', savePlot=savePlot, plotFolder=plotFolder)

f_optEq = np.ones(len(runPickleWithoutOptBig["f_obbss"]))*f_optBig
plot_values(
    data = (np.abs(runPickleWithoutOptBig["f_obbss"] - f_optEq))/np.abs(f_optEq),
    x_label="Iter",
    y_label="(f_obb - f_opt) / | f_opt |",
    plot_title="Relative gap",
    savePlot=savePlot,
    plotFolder=plotFolder,
    log=True,
)
plot_theoretical_and_real_convergence_mu_changes(
    E=EBig,
    u=uBig,
    f_opt=f_optBig,
    x_o_lam_opt=x_optBig,
    function_values=runPickleWithoutOptBig["f_obbss"],
    savePlot=savePlot,
    plotFolder=plotFolder
)
