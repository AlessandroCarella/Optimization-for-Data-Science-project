function [lambda_opt, grad_norms, lagrangian_values, t_values] = fast_gradient_method_old(E, q, u, b, Q, mu, max_iter, epsilon, lipschitzConstant)
    disp('Initializing fast gradient method.');
    
    % Start timer
    tic;

    % Initialization    
    grad_norms = zeros(max_iter, 1); % Initialize array to store gradient norms
    lagrangian_values = zeros(max_iter, 1);
    t_values = zeros(max_iter, 1);

    [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E);

    lambda = zeros(size(b));
    lambda = lambda(:);
    theta = 1;
    v = lambda;
    t = 1/lipschitzConstant;

    % Start iterations
    for k = 1:max_iter
        if mod(k, 1000) == 0
            % disp(['Iteration: ' num2str(k)]);  
            % disp(['Timestamp: ' char(datetime("now", 'Format', 'yyyy-MM-dd HH:mm:ss'))]);
        end

        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        % y_values(k, :) = y;  % Store y as a row vector

        % b1)
        % Compute the differences in y values for each arc.
        % arrayfun applies the anonymous function to each index in the range 1:length(q)
        % For each i, the function calculates the difference in y values between the start and end node of arc i.
        y_diffs = y(nodes_start) - y(nodes_end); % The resulting y_diffs vector is transposed.

        % b2) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, nodes_start, nodes_end);
        lagrangian_values(k) = lagrangian(Q, x_star, b, u, q, mu, y, y_diffs);

        % b3) Compute gradient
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
        %t = compute_new_step_size(grad_lambda, Q, lipschitzConstant); 
        t_values(k) = t;
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    disp('Fast gradient method completed.');
    
    % End timer and display elapsed time
    elapsed_time = toc;
    disp(['Elapsed time: ' num2str(elapsed_time) ' seconds.']);
end

%%%%%%%%%%%%%%%%%%%%TO TEST%%%%%%%%%%%%%%%%%%%%%%%%%%%
function new_t = compute_new_step_size(grad_lambda, Q, lipschitzConstant)
    %new_t = (norm(grad_lambda, 2)^2)/(grad_lambda' * Q * grad_lambda);
    new_t = (norm(grad_lambda)^2)/(grad_lambda' * Q * grad_lambda);
    if not((new_t > 0) && (new_t < lipschitzConstant))
        new_t = 1/lipschitzConstant;
    end
end

function [nodes_start, nodes_end] = find_indexes_for_y_diff(q, E)
    % disp ("Finding indexes for y diff")
    
    % Initialize an empty struct
    nodes_start = zeros(size(q));
    nodes_end = zeros(size(q));
    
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
        x_ij = (-q(i) + y_diff) / (2 * (full(Q(i,i)) + mu));
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
    end
end

function grad_lambda = compute_gradient(E, x_star, b)
    % disp('Computing gradient');
    
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end

function L_mu = lagrangian(Q, x_star, b, u, q, mu, y, y_diffs)
    % disp('Calculating Lagrangian function.');

    % Initialize the Lagrangian with the term -lambda' * b
    L_mu = -y' * b;  % This is a scalar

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