function [lambda_opt, grad_norms, lambda_lagrangian_values, t_values] = fast_gradient_method_3(E, q, u, b, Q, mu, max_iter, epsilon, lipschitz_constant, beta)
    fprintf('Initializing fast gradient method with backtracking.');
    tic; % Start timer

    [n, m] = size(E);
    grad_norms = zeros(max_iter, 1);
    lambda_lagrangian_values = zeros(max_iter, 1);
    t_values = zeros(max_iter, 1);

    [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E);
    lambda = 1e-3 * randn(n, 1);
    v = lambda;
    theta = 1;
    t = 1 / lipschitz_constant;
    alpha = 0.5;  % Standard choice for backtracking condition
 
    for k = 1:max_iter
        y = (1 - theta) * lambda + theta * v;
        y_diffs = y(nodes_start) - y(nodes_end);
        x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
        lambda_lagrangian_values(k) = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs);
        grad_lambda = compute_gradient(E, x_star, b);

        % Backtracking line search for step size t_k
        t_k = t;
        while compute_lagrangian(Q, x_star, b, u, q, mu, y - t_k * grad_lambda, y_diffs) > ...
              lambda_lagrangian_values(k) - (t_k / 2) * norm(grad_lambda)^2
            t_k = beta * t_k;
                    lambda_new = y - (t_k * grad_lambda);
        v = lambda + (1/theta) * (lambda_new - lambda);
        lambda = lambda_new;
        end
        t_values(k) = t_k;
        
  

        grad_norms(k) = norm(grad_lambda);
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end

        theta = max(2 / (k + 2), 1e-3);

        if mod(k, 1000) == 0
            fprintf('Iteration: %d\nTimestamp: %s\n', k, datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
        end
    end

    lambda_opt = lambda;
    fprintf('Fast gradient method with backtracking completed.\n');
    fprintf('Elapsed time: %.2f seconds.\n', toc);
end




function [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E)
    nodes_start = zeros(size(q));
    nodes_end = zeros(size(q));

    % Loop through each element in q
    for i = 1:length(q)
        nodes_start(i) = find(E(:, i) == 1); % Outgoing node
        nodes_end(i) = find(E(:, i) == -1); % Incoming node
    end
end

function x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end)
    % Initialize x_star
    x_star = zeros(size(q));
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        y_diff = y(nodes_start(i)) - y(nodes_end(i));
        % Compute the unconstrained stationary point
        x_ij = (-q(i) + y_diff) / (2 * (Q(i, i) + mu));
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
    end
end

function grad_lambda = compute_gradient(E, x_star, b)
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;

end

function L_mu = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs)
    % Initialize the Lagrangian with the term -lambda' * b
    L_mu = -y' * b;       %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    % Loop through all the arcs to compute the Lagrangian components
    for i = 1:length(q)
        % Case 1: When x_star(i) = 0 (no flow on this arc)
        if x_star(i) == 0
            continue; % No contribution to the Lagrangian from this arc
        
        % Case 2: When x_star(i) = u(i) (maximum flow on this arc)
        elseif x_star(i) >= u(i)
            % Lagrangian contribution at the upper bound
            L_mu = L_mu + ((Q(i,i) + mu) * u(i) + (q(i) + y_diffs(i))) * u(i);

        % Case 3: When 0 < x_star(i) < u(i) (interior point in the feasible region)
        else
            % Lagrangian contribution for the optimal x_star within bounds
            L_mu = L_mu + (-(q(i) + y_diffs(i))^2) / (4 * (Q(i,i) + mu));
        end
    end
end
