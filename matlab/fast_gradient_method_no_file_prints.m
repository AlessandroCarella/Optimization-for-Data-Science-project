function [lambda_opt, grad_norms, y_values] = fast_gradient_method_no_file_prints(E, q, u, b, Q, mu, max_iter, epsilon, t, fileID)
    disp('Initializing fast gradient method.');
    % Initialization
    grad_norms = zeros(max_iter, 1); % Initialize array to store gradient norms
    y_values = zeros(max_iter, length(b)); % Initialize array to store y values over time

    lambda = zeros(size(b));
    lambda = lambda(:);
    theta = 1;
    v = lambda;

    % Start iterations
    for k = 1:max_iter
        disp(['Iteration ' num2str(k)]);  

        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        y_values(k, :) = y;  % Store y as a row vector

        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E, fileID, k);
        
        % b2) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b, fileID);
        
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        
        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        
        % Update lambda
        lambda = lambda_new;

        grad_norms(k) = norm(grad_lambda); % Store the norm of the gradient
        % Stopping criterion
        if grad_norms(k) < epsilon
            fprintf(fileID, 'Convergence reached at iteration %d.\n', k);
            break;
        end

        % Update theta
        theta = 2 / (k + 2);

        %disp (grad_lambda);
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    disp('Fast gradient method completed.');
end

% TODO, the matrix E is always the same, that means that the result of the operatins
% node_start = find(E(:, i) == 1);  % Outgoing node
% node_end = find(E(:, i) == -1);   % Incoming node
% are always the same for different values of i
% instead of finding them at each operation store them in a file related to 
% the input file from which the matrices are computed and get the values
% from that file
function y_diff = compute_y_diff(E, y, i, fileID)    
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    node_start = find(E(:, i) == 1);  % Outgoing node
    node_end = find(E(:, i) == -1);   % Incoming node

    % node_start and node_end are expected to be single double variables; 
    % however, this implementation accommodates the possibility of a vector 
    % being returned by the find method.
    node_start_y_val = 0;
    node_end_y_val = 0;

    if isvector(node_start) && length(node_start) > 1
        disp('node_start is a vector of length')
        disp(length(node_start))
        for idx = 1:length(node_start)
            node_start_y_val = node_start_y_val + y(node_start(idx));
        end
    else
        node_start_y_val = y(node_start);
    end
    
    if isvector(node_end) && length(node_end) > 1
        disp('node_end is a vector of length')
        disp(length(node_end))
        for idx = 1:length(node_end)
            node_end_y_val = node_end_y_val + y(node_end(idx));
        end    
    else
        node_end_y_val = y(node_end);
    end    
    
    y_diff = +node_start_y_val - node_end_y_val;
end

function x_star = solve_primal_subproblem(q, u, y, Q, mu, E, fileID,k)
    disp("Solving primal subproblem");
    % Initialize x_star
    x_star = zeros(size(q));
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        y_diff = compute_y_diff(E, y, i, fileID);
        % Compute the unconstrained stationary point
        x_ij = (-q(i) + y_diff) / (2 * (full(Q(i,i)) + mu));
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));

        % disp ("y")
        % disp (y)
        % disp ("q")
        % disp (q)
        % disp ("q(i)")
        % disp (q(i))
        % disp ("y_diff")
        % disp (y_diff)
        % disp ("Q(i,i)")
        % disp (Q(i,i))
        % disp ("mu")
        % disp (mu)
        % disp("")
        % disp ("-(q(i) + y_diff)")
        % disp (-(q(i) + y_diff))
        % disp ("2 * (full(Q(i,i)) + mu)")
        % disp (2 * (full(Q(i,i)) + mu))
        % disp("")
        % disp ("x_star(i)")
        % disp (x_star(i))
        % disp ("-------------------------------")
        
    end
end

function grad_lambda = compute_gradient(E, x_star, b, fileID)
    disp('Computing gradient');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
end
