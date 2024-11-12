function [lambda_opt, grad_norms, y_values] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t)
    disp('Initializing fast gradient method.');
    
    % Initialization
    grad_norms = zeros(max_iter, 1); % Initialize array to store gradient norms
    y_values = zeros(max_iter, length(b)); % Initialize array to store y values over time

    indexes_for_y_diff = find_indexes_for_y_diff(q, E);

    lambda = zeros(size(b));
    lambda = lambda(:);
    theta = 1;
    v = lambda;

    % Finding identity matrix for fast computation of x_star
    n = size(Q, 1);    
    I = speye(n);
    denominator_x_star = diag(2 * (Q + mu * I));

    % Start iterations
    for k = 1:max_iter
        if mod(k, 100) == 0
            disp(['Iteration: ' num2str(k)]);  
            % Print the timestamp and iteration number
            disp(['Timestamp: ' char(datetime("now", 'Format', 'yyyy-MM-dd HH:mm:ss'))]);
        end

        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        y_values(k, :) = y;  % Store y as a row vector

        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, y,indexes_for_y_diff, denominator_x_star, u);
        
        % b2) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        
        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;

        grad_norms(k) = norm(grad_lambda); % Store the norm of the gradient
        % Stopping criterion
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end

        % Update theta
        theta = 2 / (k + 2);

        %TO TEST
        %t = compute_new_step_size(grad_lambda, Q); 
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    disp('Fast gradient method completed.');
end

%%%%%%%%%%%%%%%%%%%%TO TEST%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function new_t = compute_new_step_size(grad_lambda, Q)
    new_t = (norm(grad_lambda, 2)^2)/(grad_lambda' * Q * grad_lambda);
end

function indexes_for_y_diff = find_indexes_for_y_diff(q, E)
    % disp ("Finding indexes for y diff")
    
    % Initialize an empty struct
    indexes_for_y_diff = struct();
    
    % Loop through each element in q
    for i = 1:length(q)
        node_start = find(E(:, i) == 1);  % Outgoing node
        node_end = find(E(:, i) == -1);   % Incoming node
        
        % Create a nested struct for each entry i with a simpler field name
        indexes_for_y_diff.(sprintf('arc_%d', i)) = struct('node_start', node_start, 'node_end', node_end);
    end
end

function x_star = solve_primal_subproblem(q, y, indexes_for_y_diff, denominator_x_star, u)
    % disp("Solving primal subproblem")
    
    % Compute the differences in y values for each arc.
    % arrayfun applies the anonymous function to each index in the range 1:length(q)
    % For each i, the function calculates the difference in y values between the start and end node of arc i.
    y_diffs = arrayfun(@(i) y(indexes_for_y_diff.(sprintf('arc_%d', i)).node_start) - ...
                          y(indexes_for_y_diff.(sprintf('arc_%d', i)).node_end), ...
                          1:length(q))'; % The resulting y_diffs vector is transposed.

    % x_star = max(0, min(u, (-q + y_diffs)/(2 * (Q + mu * I)))) 
    x_star = max(0, min(u, (-q + y_diffs) ./ denominator_x_star));

    x_star = diag(x_star);
    disp ("end")
end

function grad_lambda = compute_gradient(E, x_star, b)
    % disp('Computing gradient');
    
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end
