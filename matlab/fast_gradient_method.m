function [lambda_opt] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t)
    fprintf('Initializing fast gradient method.\n');
    % Initialization
    lambda = zeros(size(q)); % Dual variable, match size with q
    theta = 1; % Initial theta
    v = lambda; % Auxiliary variable

    % Start iterations
    for k = 1:max_iter
        fprintf('Iteration %d\n', k);
        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        y = y(:);
        
        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E);
        
        % b2) Compute gradient
        grad_lambda = compute_gradient(E, y, b);
        fprintf('Size of y: %s\n', mat2str(size(y))); % Print the size of y
        fprintf('Size of x_star: %s\n', mat2str(size(x_star))); % Print the size of y
        
        %%%%%%%%%%%%%%%%TO FIX%%%%%%%%%%%%%%%%%%%
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        
        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;
        
        %%%%%%%%%%%%%%%%TO FIX%%%%%%%%%%%%%%%%%%%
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
    node_start = find(E(:, i) == -1);  % Outgoing node
    node_end = find(E(:, i) == 1);     % Incoming node
    
    % Compute the dual variable difference (lambda_i - lambda_j)
    lambda_diff = lambda(node_start) - lambda(node_end);
end

function x_star = solve_primal_subproblem(q, u, lambda, Q, mu, E)
    fprintf('Solving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        lambda_diff = compute_lambda_diff(E, lambda, i);
        
        % Compute the unconstrained stationary point
        x_ij = -(q(i) + lambda_diff) / (2 * (Q(i) + mu));
        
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

function L_mu = lagrangian(E, x_star, b, lambda, Q, mu, u, q)
    fprintf('Calculating Lagrangian function.\n');

    % Initialize the Lagrangian with the term -lambda' * b
    L_mu = -lambda' * b;  % This is a scalar

    % Loop through all the arcs to compute the Lagrangian components
    for i = 1:length(q)
        % Case 1: When x_star(i) = 0 (no flow on this arc)
        if x_star(i) == 0
            continue; % No contribution to the Lagrangian from this arc
        
        % Case 2: When x_star(i) = u(i) (maximum flow on this arc)
        elseif x_star(i) >= u(i)
            % Dual variable difference   
            lambda_diff = compute_lambda_diff(E, lambda, i);
            
            % Lagrangian contribution at the upper bound
            L_mu = L_mu + ((Q(i) + mu) * u(i) + (q(i) + lambda_diff)) * u(i);
        
        % Case 3: When 0 < x_star(i) < u(i) (interior point in the feasible region)
        else
            % Dual variable difference
            lambda_diff = compute_lambda_diff(E, lambda, i);
            
            % Lagrangian contribution for the optimal x_star within bounds
            L_mu = L_mu + (-(q(i) + lambda_diff)^2) / (4 * (Q(i) + mu));
        end
    end
end
