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
    
    t = 1/lipschitz_constant - 1e-10;

    % Iterate until convergence or max iterations
    for k = 1:max_iter
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % FAST GRADIENT METHOD
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % Extrapolate y_k
        % a)
        y = (1 - theta) * lambda + theta * v;

        % Compute the differences in y values for each arc
        y_diffs = y(nodes_end) - y(nodes_start);
        
        % Solve primal subproblem for y
        x_star_y = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
        
        % Compute gradient at y
        grad_lambda = compute_gradient(E, x_star_y, b);
        norm_grad_lambda = norm(grad_lambda);
        
        % Compute phi(y)
        phi_y = compute_lagrangian(Q, x_star_y, b, u, q, mu, y, y_diffs);
        
        % Compute lambda_k+1
        lambda_new = y - (t * grad_lambda);
        
        % Compute phi(lambda_k+1)
        lambda_new_diffs = lambda_new(nodes_end) - lambda_new(nodes_start);
        x_star_lambda_new = solve_primal_subproblem(q, u, lambda_new, Q, mu, nodes_start, nodes_end);
        phi_lambda_new = compute_lagrangian(Q, x_star_lambda_new, b, u, q, mu, lambda_new, lambda_new_diffs);

        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % BACKTRACKING LINE SEARCH
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        while phi_lambda_new < (phi_y - ((t/2) * (norm_grad_lambda ^ 2)))
            % a) Update step size
            t = beta * t;
            fprintf('\tBacktrack line search Step Size: %.6f\n', t);
            
            % b) Update theta
            theta = compute_theta_k(theta, beta);
            
            % c) Recompute y
            y = (1 - theta) * lambda + theta * v;
            y_diffs = y(nodes_end) - y(nodes_start);
            
            % Recompute x_star_y and phi_y
            x_star_y = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
            phi_y = compute_lagrangian(Q, x_star_y, b, u, q, mu, y, y_diffs);
            
            % Recompute gradient
            grad_lambda = compute_gradient(E, x_star_y, b);
            norm_grad_lambda = norm(grad_lambda);
            
            % d) Recompute lambda_new
            lambda_new = y - (t * grad_lambda);
            lambda_new_diffs = lambda_new(nodes_end) - lambda_new(nodes_start);
            
            % Recompute phi_lambda_new
            x_star_lambda_new = solve_primal_subproblem(q, u, lambda_new, Q, mu, nodes_start, nodes_end);
            phi_lambda_new = compute_lagrangian(Q, x_star_lambda_new, b, u, q, mu, lambda_new, lambda_new_diffs);
            
            % e) Update v
            v = lambda + (1/theta) * (lambda_new - lambda);
        end

        % Update v and lambda for next iteration
        v = lambda + (1/theta) * (lambda_new - lambda);
        lambda = lambda_new;
        
        % Store values at iteration k for plots
        grad_norms(k) = norm_grad_lambda;
        lambda_lagrangian_values(k) = phi_lambda_new;
        t_values(k) = t;

        % Check stopping criterion
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end        
        
        % Logging output
        if mod(k, 1000) == 0
            fprintf('Iteration: %d, Grad Norm: %.6f, Step Size: %.6f\n', k, grad_norms(k), t);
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
