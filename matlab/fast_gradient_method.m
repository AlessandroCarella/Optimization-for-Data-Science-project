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
        x_star = solve_primal_subproblem(E, q, u, y, Q, mu);
        
        % c) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b);
        
        % d) Update lambda using the gradient
        lambda_new = y - t * grad_lambda;
        
        % e) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;
        
        % Store the Lagrangian value
        history(k) = lagrangian(E, x_star, b, lambda, Q, mu, u, q);
        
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

function x_star = solve_primal_subproblem(E, q, u, lambda, Q, mu)
    fprintf('Solving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));
    
    % Loop through all variables to compute optimal x_star
    for i = 1:length(q)
        % Compute the unconstrained stationary point
        k = q(i) + lambda(i);
        x_ij = -k / (2 * (Q(i) + mu));
        
        % Project onto the feasible set
        x_star(i) = max(0, min(u(i), x_ij));
    end
end

function grad_lambda = compute_gradient(E, x_star, b)
    fprintf('Computing gradient.\n');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end

function L_mu = lagrangian(E, x_star, b, lambda, Q, mu, u, q)
    fprintf('Calculating Lagrangian value.\n');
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
