function [lambda_opt, grad_norms, lambda_lagrangian_values, lipschitzConstant] = fast_gradient_method(E, q, u, b, Q, max_iter, epsilon)
    fprintf('Initializing fast gradient method.\n');

    mu = compute_mu(u, epsilon);
    lipschitzConstant = get_lipschitz_constant(E, mu);
    stepSize = 1/lipschitzConstant;
    
    tic; % Start timer

    [n, ~] = size(E);

    % Trackers initialization
    grad_norms = zeros(max_iter, 1);
    lambda_lagrangian_values = zeros(max_iter, 1);

    % Fast retrieval of indexes for lambda delta
    [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E);

    % Variables initialization
    lambda = zeros(n, 1);    
    theta = 1;
    v = lambda;
 
    % Iterate until convergence or max iterations
    for k = 1:max_iter
        % a)
        y = (1 - theta) * lambda + theta * v;

        % b)
        % Solve primal subproblem
        y_diffs = y(nodes_start) - y(nodes_end);
        x_star = solve_primal_subproblem(q, u, Q, mu, y_diffs, nodes_start, nodes_end);
        % Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        % Update of lambda
        lambda_new = y - (stepSize * grad_lambda);

        % c)
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda and theta values for next iteration
        lambda = lambda_new;
        theta = 2 / (k + 2);

        % Update trackers
        grad_norms(k) = norm(grad_lambda);
        lambda_lagrangian_values(k) = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs, nodes_start, nodes_end);
        
        % Stopping criterion check
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end

        if mod(k, 1000) == 0
            fprintf('Iteration: %d\nTimestamp: %s\n', k, datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
        end

    end

    lambda_opt = lambda;
    fprintf('Fast gradient method completed.\n');
    elapsed_time = toc;
    fprintf('Elapsed time: %.2f seconds.\n', elapsed_time);
end

function mu = compute_mu(u, epsilon)    
    K = norm(u, 2)^2;
    
    mu = epsilon / (2 * K);
end

function L = get_lipschitz_constant(E, mu)    
    L = ((normest(E))^2)/mu; % normest is the norm 2 of a sparse matrix
end

function [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E)
    nodes_start = zeros(size(q));
    nodes_end = zeros(size(q));

    for i = 1:length(q)
        nodes_start(i) = find(E(:, i) == 1); % Outgoing node
        nodes_end(i) = find(E(:, i) == -1); % Incoming node
    end
end

function x_star = solve_primal_subproblem(q, u, Q, mu, y_diffs, nodes_start, nodes_end)
    n = length(q);
    x_star = zeros(n, 1);
    
    for i = 1:n
        Qij = Q(nodes_start(i), nodes_end(i));
        x_ij = (-q(i) + y_diffs(i)) / (2 * (Qij + mu));

        % Projection onto the interval [0, u(i)]
        x_star(i) = min(max(x_ij, 0), u(i));
    end
end
    
function grad_lambda = compute_gradient(E, x_star, b)
    grad_lambda = E * x_star - b;
end

function L_mu = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs, nodes_start, nodes_end)
    L_mu = -y' * b;

    for i = 1:length(q)
        % Lower bound
        if x_star(i) <= 0
            continue;

        % Upper bound
        elseif x_star(i) >= u(i)
            Qij = Q(nodes_start(i), nodes_end(i));
            L_mu = L_mu + ((Qij + mu) * u(i) + (q(i) + y_diffs(i))) * u(i);

        % In bounds
        else
            Qij = Q(nodes_start(i), nodes_end(i));
            L_mu = L_mu + (-(q(i) + y_diffs(i))^2) / (4 * (Qij + mu));
        end
    end
end
