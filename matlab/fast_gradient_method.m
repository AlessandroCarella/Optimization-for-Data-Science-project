function [lambda_opt, grad_norms, lagrangian_values, t_values] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, lipschitz_constant)
    fprintf('Initializing fast gradient method.\n');
    tic; % Start timer

    % Initialization
    grad_norms = zeros(max_iter, 1); 
    lagrangian_values = zeros(max_iter, 1);
    t_values = zeros(max_iter, 1);
    [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E);

    lambda = zeros(size(b));    
    lambda = lambda(:);
    theta = 1;
    v = lambda;
    
    t = 1/lipschitz_constant;

    % Iterate until convergence or max iterations
    for k = 1:max_iter
        % Extrapolate y_k
        y = (1 - theta) * lambda + theta * v;

        % Compute y_diffs
        % Compute the differences in y values for each arc. 
        y_diffs = y(nodes_start) - y(nodes_end);

        % Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
        lagrangian_values(k) = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs);

        % Compute gradient
        grad_lambda = compute_gradient(E, x_star, b, false);

        % Update lambda and auxiliary variable v
        lambda_new = y - (t * grad_lambda);
        v = lambda + (1/theta) * (lambda_new - lambda);
        lambda = lambda_new;

        grad_norms(k) = norm(grad_lambda);
        % Stopping criterion
        if grad_norms(k) < epsilon
            fprintf('Convergence reached at iteration %d.\n', k);
            break;
        end

        theta = 2 / (k + 2);

        if mod(k, 1000) == 0
            fprintf('Iteration: %d\nTimestamp: %s\n', k, datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
        end
        
        % Find step size (not in use)
        % t_values(k) = compute_new_step_size(grad_lambda, E, lipschitz_constant, false);
    end

    lambda_opt = lambda;
    fprintf('Fast gradient method completed.\n');
    elapsed_time = toc;
    fprintf('Elapsed time: %.2f seconds.\n', elapsed_time);
    disp (t)
end

%%%%%%%%%%%%%%%%%%%%TO TEST%%%%%%%%%%%%%%%%%%%%%%%%%%%
function new_t = compute_new_step_size(g, E, lipschitz_constant, print)
    if print
        disp("Debug information:");
        disp("Size of g:"); disp(size(g));
        disp("Size of E:"); disp(size(E));
        disp("Values in g:"); disp(g);
        disp("First few values in E:"); disp(E(1:min(5,size(E,1)), 1:min(5,size(E,2))));
    end
    
    % Simpler computation focusing on gradient
    numerator = norm(g, 2)^2;
    
    % Use E*E' as an approximation of the Hessian
    denominator = g' * E * g;
    
    new_t = numerator / denominator;
    
    if print
        disp("Computed step size:"); disp(new_t);
    end
end

function [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E)
    nodes_start = zeros(size(q));
    nodes_end = zeros(size(q));
    
    
    % Loop through each element in q

    % Loop through each element in q
    for i = 1:length(q)
        nodes_start(i) = find(E(:, i) == 1); % Outgoing node
        nodes_end(i) = find(E(:, i) == -1); % Incoming node
    end
end

function x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end)
    %disp("Solving primal subproblem");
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

function grad_lambda = compute_gradient(E, x_star, b, print)
    if print 
        disp('Compute grad_lambda')
        disp ("E")
        disp (size(E))
        disp("x_star")
        disp(size(x_star))
        disp("b")
        disp(size(b))
    end
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end

function L_mu = compute_lagrangian(Q, x_star, b, u, q, mu, y, y_diffs)
    % Initialize the Lagrangian with the term -lambda' * b
    L_mu = -y' * b;

    % Loop through all the arcs to compute the Lagrangian components
    for i = 1:length(q)
        % Case 1: When x_star(i) = 0 (no flow on this arc)
        if x_star(i) == 0
            continue; % No contribution to the Lagrangian from this arc
        
        % Case 2: When x_star(i) = u(i) (maximum flow on this arc)
        elseif x_star(i) >= u(i)
            % Lagrangian contribution at the upper bound
            L_mu = L_mu + ((Q(i) + mu) * u(i) + (q(i) + y_diffs(i))) * u(i);

        % Case 3: When 0 < x_star(i) < u(i) (interior point in the feasible region)
        else
            % Lagrangian contribution for the optimal x_star within bounds
            L_mu = L_mu + (-(q(i) + y_diffs(i))^2) / (4 * (Q(i) + mu));
        end
    end
end

