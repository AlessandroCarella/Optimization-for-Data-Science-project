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

function L = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder)
    % finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
    % Derive the filename for saving/loading the Lipschitz constant
    lipschitz_filename = fullfile(folderPath, [allFilesInInstancesFolder(fileIndex).name, '_lipschitz.mat']);
    % Check if the Lipschitz constant file exists and load it, otherwise calculate and save it
    if isfile(lipschitz_filename)
        disp('Loading Lipschitz constant from file:');
        disp(lipschitz_filename);

        data = load(lipschitz_filename, '-mat');
        L = data.L;
    else
        disp('Calculating Lipschitz constant.');
        
        L = ((normest(E))^2)/mu;

        disp('Saving Lipschitz constant to file');
        save(lipschitz_filename, 'L', '-mat');
    end
end

function y_diff = compute_y_diff(E, y, i)     
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    node_start = find(E(:, i) == 1);  % Outgoing node
    node_end = find(E(:, i) == -1);   % Incoming node
    
    y_diff = y(node_start) - y(node_end);
end


function [lambda_opt, x_opt] = smoothed_gradient_method(Q, q, E, b, u, mu, max_iter, tol, alpha)
    % Inputs:
    % Q - diagonal of the positive semidefinite matrix in the quadratic term
    % q - linear term vector in the objective function
    % E - node-arc incidence matrix
    % b - supply/demand vector
    % u - upper bounds for the variable x
    % mu - smoothing parameter
    % max_iter - maximum number of iterations
    % tol - tolerance for convergence
    % alpha - step size for gradient ascent

    % Initialize lambda (dual variables) and set tolerance and iteration counter
    m = length(q);
    lambda = zeros(size(b));  % Start with zero vector for lambda
    iter = 0;
    theta = 1; % from main.m
    v = lambda; % from main.m

    % Initialize storage for gradient norms
    grad_norms = zeros(max_iter + 1, 1);
    
    % Main loop for the smoothed gradient ascent
    while iter < max_iter
        disp (iter);
        y = (1-theta) * lambda + theta * v; 

        % Step 1: Compute optimal x given current lambda
        x = zeros(m, 1);
        for i = 1:m
            % Calculate optimal x_i given lambda (that is y in this case)
            x_star = -(-q(i) + compute_y_diff(E, y, i)) / (2 * (Q(i) + mu));
            x(i) = max(0, min(u(i), x_star));  % Projection onto [0, u_i]
        end
        
        % Step 3: Compute gradient of the Lagrangian with respect to lambda
        grad_lambda = E * x - b;
        
        % Step 4: Update lambda using gradient ascent
        lambda_new = y + alpha * grad_lambda;
        
        v = lambda + (1/theta)*(lambda_new - lambda);

        lambda = lambda_new;

        theta = (2/(iter + 1 + 2));

        % Step 5: Check convergence criterion
        if norm(grad_lambda) < tol
            break;
        end
        
        % Store the gradient norm for plotting
        grad_norms(iter + 1) = norm(grad_lambda);

        iter = iter + 1;
    end
    
    % Trim unused entries in grad_norms if we converged early
    grad_norms = grad_norms(1:iter);
    
    % Create convergence plot
    figure;
    semilogy(0:iter-1, grad_norms, 'b-', 'LineWidth', 1.5);
    grid on;
    xlabel('Iteration');
    ylabel('Gradient Norm');
    title('Convergence of Gradient Norm');

    % Output the optimal lambda and the corresponding x
    lambda_opt = lambda;
    x_opt = x;
end

max_iter = 100; % Maximum number of iterations
% Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 2;
% Initialize dual variables
epsilon = 1e-3; % Stopping tolerance
% Values for the generation of Q
alpha = 100;
p = 0.3;

logFileName = sprintf('log_fast_gradient_method_%d.txt', fileIndex);
fileID = fopen(logFileName, 'w');

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

disp('Reading data from file:');
disp(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));

[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);
lambda = zeros(size(b)); % Dual variable

mu = compute_mu(u, epsilon);

% Step size
lipschitzConstant = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder);

t = 1/lipschitzConstant + 10;

disp('Starting fast gradient method.');

[lambda_opt, x_opt] = smoothed_gradient_method(Q, q, E, b, u, mu, max_iter, epsilon, t);

objective = x_opt' * Q * x_opt + q * x_opt; % Define the objective function
objective_value = double(objective); % Convert sdpvar to numeric

disp("lambda_opt")
disp (lambda_opt)
disp ("x_opt")
disp (x_opt)
disp ("objective_value")
disp (objective_value)