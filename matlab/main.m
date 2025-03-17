function mu = compute_mu(u, epsilon)
    % This function calculates the value of mu based on the input vector u and tolerance epsilon.
    % Inputs:
    %   u - the vector of values
    %   epsilon - the tolerance
    % Output:
    %   mu - the calculated value of mu
    
    % Calculate K = ||u||_2^2 (the squared 2-norm of the vector u)
    K = norm(u, 2)^2;
    
    % Calculate mu using the formula: mu = epsilon / (2 * K)
    mu = epsilon / (2 * K);
end

function L = get_lipschitz_constant(E, mu)
    disp('Calculating Lipschitz constant.');
    
    L = ((normest(E))^2)/mu; % normest is the norm 2 of a sparse matrix
end

function plotValues(data, x_label, y_label, plot_title, varargin)
    % Generalized function to plot data with optional logarithmic scaling.
    % Parameters:
    %   data: Array of y values to plot.
    %   x_label: Label for the x-axis.
    %   y_label: Label for the y-axis.
    %   plot_title: Title of the plot.
    %   varargin: Optional arguments for customization:
    %       - 'log': if true, plots on a logarithmic scale (default false).
    %       - 'lineStyle': specify line style (default '-o').

    % Parse optional arguments
    p = inputParser;
    addParameter(p, 'log', false, @islogical);
    addParameter(p, 'lineStyle', '-o', @ischar);
    parse(p, varargin{:});
    log_scale = p.Results.log;
    line_style = p.Results.lineStyle;
    
    % Create plot
    figure;
    x_values = 1:length(data);
    if log_scale
        semilogy(x_values, data, line_style);
    else
        plot(x_values, data, line_style);
    end
    xlabel(x_label);
    ylabel(y_label);
    title(plot_title);
    grid on;
end

function plot_theoretical_and_real_convergence(E, lambda_opt, grad_norms, lipschitzConstant, max_iter)
    [n, ~] = size(E);
    k_values = 1:max_iter;
    theoretical_convergence = (2 * norm(zeros(n, 1) - lambda_opt)^2) ./ (1/lipschitzConstant*(k_values + 1).^2);

    % Plot for theoretical convergence and actual 
    figure;
    semilogy(k_values, grad_norms, '-o', 'DisplayName', 'Actual convergence');
    hold on;
    semilogy(k_values, theoretical_convergence, '--r', 'DisplayName', 'Theoretical convergence');
    xlabel('Iterations');
    ylabel("Gradient's norm");
    title('Confronto tra convergenza teorica e osservata');
    legend;
    grid on;
end

% Values to choose
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
    % Values for the generation of Q
alpha = 100;
p = 0.3;
beta = 0.5;

% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/goto8_8_1.dmx";
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/AAA.dmx";

problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\goto8_8_1.dmx";
% problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\AAA.dmx";

disp('Loading data:');
disp(problemMdxFilePath);
[Q, q, E, u, b] = get_problem_data(problemMdxFilePath, alpha, p);

%mu
mu = compute_mu(u, epsilon);

% Step size
lipschitzConstant = get_lipschitz_constant(E, mu);

disp('Starting fast gradient method.');

[lambda_opt, grad_norms, lagrangian_values, t_values] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, lipschitzConstant, beta);

% Plot for theoretical convergence and actual 
plot_theoretical_and_real_convergence(E, lambda_opt, grad_norms, lipschitzConstant, max_iter);

% Plot gradient norms (linear scale)
plotValues(grad_norms, 'Iteration', 'Norm of Gradient', 'Norm of Gradient over Iterations');

% Plot gradient norms (logarithmic scale)
plotValues(grad_norms, 'Iteration', 'Norm of Gradient (Log Scale)', 'Norm of Gradient over Iterations (Logarithmic Scale)', 'log', true);

% Plot Lagrangian values
plotValues(lagrangian_values, 'Iteration', 'Lagrangian Value', 'Convergence of the Lagrangian Dual Problem');

% Plot step sizes
%plotValues(t_values, 'Iteration', 'Step size', 'Step size over Iterations');