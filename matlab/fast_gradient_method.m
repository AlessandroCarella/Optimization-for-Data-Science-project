function [lambda_opt] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t)
    fprintf('Initializing fast gradient method.\n');
    % Initialization
    lambda = zeros(size(b)); % Dual variable, match size with q
    lambda = lambda(:);
    theta = 1; % Initial theta
    v = lambda; % Auxiliary variable

    % Start iterations
    for k = 1:max_iter
        fprintf('Iteration %d\n', k);
        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;

        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E);

        % b2) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        
        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;

        % Stopping criterion
        if norm(grad_lambda) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end
        
        % Update theta
        theta = 2 / (k + 2);
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    fprintf('Fast gradient method completed.\n');
end

function lambda_diff = compute_lambda_diff(E, lambda, i)
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    node_start = find(E(:, i) == 1);  % Outgoing node
    node_end = find(E(:, i) == -1);   % Incoming node

    % node_start and node_end are expected to be single double variables; 
    % however, this implementation accommodates the possibility of a vector 
    % being returned by the find method.
    node_start_lambda_val = 0;
    node_end_lambda_val = 0;

    if isvector(node_start)
        for idx = 1:length(node_start)
            node_start_lambda_val = node_start_lambda_val + lambda(node_start(idx));
        end
    else
        node_start_lambda_val = lambda(node_start);
    end
    if isvector(node_end)
        for idx = 1:length(node_end)
            node_end_lambda_val = node_end_lambda_val + lambda(node_end(idx)); % Corrected indexing
        end    
    else
        node_end_lambda_val = lambda(node_end);
    end

    lambda_diff = node_start_lambda_val - node_end_lambda_val;
end

function x_star = solve_primal_subproblem(q, u, lambda, Q, mu, E)
    fprintf('Solving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        lambda_diff = compute_lambda_diff(E, lambda, i);
        
        % Compute the unconstrained stationary point
        x_ij = -(q(i) + lambda_diff) / (2 * (Q(i) + mu));
        
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
    end
end

function grad_lambda = compute_gradient(E, x_star, b)
    fprintf('Computing gradient.\n');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end
