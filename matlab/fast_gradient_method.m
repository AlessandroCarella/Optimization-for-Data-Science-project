function [lambda_opt, history] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t)
    fprintf('Initializing fast gradient method.\n');
    % Initialization
    lambda = zeros(size(b)); % Dual variable, match size with q
    theta = 1; % Initial theta
    v = lambda; % Auxiliary variable
    
    history = zeros(max_iter, 1); % Store Lagrangian values for each iteration

    % Start iterations
    for k = 1:max_iter
        fprintf('Iteration %d\n', k);
        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        
        % b) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E);
        
        % c) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        
        % d) Update lambda using the gradient
        lambda_new = y - t * grad_lambda;
        
        % e) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;
        
        % Store the Lagrangian value
        history(k) = lagrangian(x_star, b, lambda, Q, mu, u, q);
        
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

function x_star = solve_primal_subproblem(q, u, lambda, Q, mu, E)
    fprintf('Solving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        % Find the nodes associated with arc i using the incidence matrix E
        % node_start = node where the arc leaves (E(node_start, i) = -1)
        % node_end = node where the arc enters (E(node_end, i) = 1)
        node_start = find(E(:, i) == -1);  % Outgoing node
        node_end = find(E(:, i) == 1);     % Incoming node
        
        % Compute the dual variable difference (lambda_i - lambda_j)
        lambda_diff = lambda(node_start) - lambda(node_end);
        
        % Compute the unconstrained stationary point
        k = q(i) + lambda_diff;
        x_ij = -k / (2 * (Q(i) + mu));
        
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
    end
    
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);
end

function grad_lambda = compute_gradient(E, x_star, b)
    fprintf('Computing gradient.\n');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end

%%%%%%%%%%%%%%%%%%TO FIX%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function L_mu = lagrangian(x_star, b, lambda, Q, mu, u, q)
    fprintf('Calculating Lagrangian function.\n');
    % Calculate the Lagrangian value
    L_mu = -lambda' * b; % This term is constant
    
    for i = 1:length(q)
        if x_star(i) == 0
            continue; % Skip zero terms
        elseif x_star(i) == u(i)
            L_mu = L_mu + (Q(i) + mu) * u(i)^2 + (q(i) + lambda(i)) * u(i);
        else
            % Optimal case for 0 < x_star < u
            L_mu = L_mu + (-(q(i) + lambda(i))^2) / (4 * (Q(i) + mu));
        end
    end
end
