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
    
    % Main loop for the smoothed gradient ascent
    while iter < max_iter
        % Step 1: Compute optimal x given current lambda
        x = zeros(m, 1);
        for i = 1:m
            % Calculate optimal x_i given lambda
            x_star = (-q(i) - (E(:, i)' * lambda)) / (2 * (Q(i) + mu));
            x(i) = max(0, min(u(i), x_star));  % Projection onto [0, u_i]
        end
        
        % Step 2: Compute the Lagrangian function value
        lagrangian_val = -lambda' * b;
        for i = 1:m
            if x(i) == 0
                lagrangian_val = lagrangian_val;  % No addition for this case
            elseif x(i) == u(i)
                lagrangian_val = lagrangian_val + (Q(i) + mu) * u(i)^2 + q(i) * u(i) + u(i) * (E(:, i)' * lambda);
            else
                lagrangian_val = lagrangian_val - (q(i) + E(:, i)' * lambda)^2 / (4 * (Q(i) + mu));
            end
        end
        
        % Step 3: Compute gradient of the Lagrangian with respect to lambda
        grad_lambda = E * x - b;
        
        % Step 4: Update lambda using gradient ascent
        lambda = lambda + alpha * grad_lambda;
        
        % Step 5: Check convergence criterion
        if norm(grad_lambda) < tol
            break;
        end
        
        iter = iter + 1;
    end
    
    % Output the optimal lambda and the corresponding x
    lambda_opt = lambda;
    x_opt = x;
end


% Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 1;
% Initialize dual variables
epsilon = 1e-3; % Stopping tolerance
max_iter = 10000; % Maximum number of iterations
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