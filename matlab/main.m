% Parameters
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
% Values for the generation of Q
alpha = 100;
rho = 0.3;

% Problem files (absolute path for the 2 working machines) %TODO update to dynamic for files iteration
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/goto8_8_1.dmx";
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/AAA.dmx";

problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\goto8_8_1.dmx";
% problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\AAA.dmx";

disp('Loading data from:');
disp(problemMdxFilePath);
[Q, q, E, u, b] = get_problem_data(problemMdxFilePath, alpha, rho);

disp('Starting fast gradient method.');

[lambda_opt, grad_norms, lagrangian_values, lipschitzConstant] = fast_gradient_method(E, q, u, b, Q, max_iter, epsilon);

% Plot for theoretical convergence and actual 
plot_theoretical_and_real_convergence(E, lambda_opt, grad_norms, lipschitzConstant, max_iter);

% Plot gradient norms (linear scale)
plotValues(grad_norms, 'Iteration', 'Norm of Gradient', 'Norm of Gradient over Iterations');

% Plot gradient norms (logarithmic scale)
plotValues(grad_norms, 'Iteration', 'Norm of Gradient (Log Scale)', 'Norm of Gradient over Iterations (Logarithmic Scale)', 'log', true);

% Plot Lagrangian values
plotValues(lagrangian_values, 'Iteration', 'Lagrangian Value', 'Convergence of the Lagrangian Dual Problem');


function plotValues(data, x_label, y_label, plot_title, varargin)
    p = inputParser;
    addParameter(p, 'log', false, @islogical);
    addParameter(p, 'lineStyle', '-o', @ischar);
    parse(p, varargin{:});
    log_scale = p.Results.log;
    line_style = p.Results.lineStyle;
    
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

    figure;
    semilogy(k_values, grad_norms, '-o', 'DisplayName', 'Actual convergence');
    hold on;
    semilogy(k_values, theoretical_convergence, '--r', 'DisplayName', 'Theoretical convergence');
    xlabel('Iterations');
    ylabel("Gradient's norm");
    title('Theoretical convergence vs Actual convergence');
    legend;
    grid on;
end