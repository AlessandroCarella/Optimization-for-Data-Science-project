function [lambda_opt, grad_norms, lambda_lagrangian_values, t_values] = fast_gradient_method_2(E, q, u, b, Q, mu, max_iter, epsilon, lipschitz_constant, beta)
    fprintf('Initializing fast gradient method.\n');
    tic; % Start timer

    % Get dimensions
    [n, m] = size(E);

    % Initialization
    grad_norms = zeros(max_iter, 1); 
    lambda_lagrangian_values = zeros(max_iter, 1);
    t_values = zeros(max_iter, 1);

    [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E);

    lambda = zeros(n, 1);    
    v = lambda;
    theta = 1;
    
    t = 1/lipschitz_constant - 1e-6;

    % Iterate until convergence or max iterations
    for k = 1:max_iter
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % FAST GRADIENT METHOD
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % Extrapolate y_k
        % a)
        y = (1 - theta) * lambda + theta * v;

        % Compute the differences in y values for each arc. 
        y_diffs = y(nodes_start) - y(nodes_end);
        lambda_diffs = lambda(nodes_start) - lambda(nodes_end);
        % Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
        phi_y = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs);
        phi_lambda_k_plus_1 = compute_lagrangian(Q, x_star, b, u, q, mu, lambda, lambda_diffs);
        
        % Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        norm_grad_lambda = norm(grad_lambda);

        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % BACKTRACKING LINE SEARCH
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % phi_y mancante
        while phi_lambda_k_plus_1 > (phi_y - ((t/2) * (norm_grad_lambda ^ 2)))
            % a)
            t = beta * t;
            
            % b)
            theta = compute_theta_k(theta, beta);
            
            % c)
            y = (1 - theta) * lambda + theta * v;

            %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
            % BACK TO FAST GRADIENT METHOD TO FIND NEW VALUES OF:
            % phi_lambda_k_plus_1
            % norm_grad_lambda 
            %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

            % Compute the differences in y values for each arc. 
            y_diffs = y(nodes_start) - y(nodes_end);
            lambda_diffs = lambda(nodes_start) - lambda(nodes_end);
            % Solve primal subproblem
            x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
            phi_y = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs);
            phi_lambda_k_plus_1 = compute_lagrangian(Q, x_star, b, u, q, mu, lambda, lambda_diffs);

            % Compute gradient
            grad_lambda = compute_gradient(E, x_star, b);
            norm_grad_lambda = norm(grad_lambda);

            %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
            % BACK TO BACKTRACKING LINE SEARCH
            %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
            
            % d)
            lambda_new = y - (t * grad_lambda);

            % e)
            v = lambda + (1/theta) * (lambda_new - lambda);
            
            % Update previous value of lambda for next iteration
            lambda = lambda_new;
        end

        % Store values at iteration k for plots
        grad_norms(k) = norm_grad_lambda;
        lambda_lagrangian_values(k) = phi_lambda_k_plus_1;
        t_values(k) = t;

        % Check stopping criterion
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end        
        
        % Logging output
        if mod(k, 1000) == 0
            fprintf('Iteration: %d\nTimestamp: %s\n', k, datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
        end
        
    end

    lambda_opt = lambda;
    fprintf('Fast gradient method completed.\n');
    elapsed_time = toc;
    fprintf('Elapsed time: %.2f seconds.\n', elapsed_time);
end
    
function theta = compute_theta_k (prev_theta, beta) 
    prev_theta_squared_times_beta = (prev_theta^2) * beta;

    nominator = ( -1 + sqrt(1 + (4 / prev_theta_squared_times_beta))) * prev_theta_squared_times_beta;

    theta = nominator/2;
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

function L_mu = compute_lagrangian(Q, x_star, b, u, q, mu, lambda, lambda_diffs)
    % Initialize the Lagrangian with the term -lambda' * b
    L_mu = -lambda' * b;

    % Loop through all the arcs to compute the Lagrangian components
    for i = 1:length(q)
        % Case 1: When x_star(i) = 0 (no flow on this arc)
        if x_star(i) == 0
            continue; % No contribution to the Lagrangian from this arc
        
        % Case 2: When x_star(i) = u(i) (maximum flow on this arc)
        elseif x_star(i) >= u(i)
            % Lagrangian contribution at the upper bound
            L_mu = L_mu + ((Q(i,i) + mu) * u(i) + (q(i) + lambda_diffs(i))) * u(i);

        % Case 3: When 0 < x_star(i) < u(i) (interior point in the feasible region)
        else
            % Lagrangian contribution for the optimal x_star within bounds
            L_mu = L_mu + (-(q(i) + lambda_diffs(i))^2) / (4 * (Q(i,i) + mu));
        end
    end
end
