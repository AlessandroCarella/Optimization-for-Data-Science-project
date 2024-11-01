function [lambda_opt] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t, fileID)
    %fprintf(fileID, 'Initializing fast gradient method.\n');
    % Initialization
    lambda = zeros(size(b));
    lambda = lambda(:);
    theta = 1;
    v = lambda;

    %fprintf(fileID, 'lambda:\n%s\n', mat2str(lambda));
    %fprintf(fileID, 'theta:\n%f\n', theta);
    %fprintf(fileID, 'v:\n%s\n', mat2str(v));
    
    % Start iterations
    for k = 1:max_iter
        %fprintf(fileID, '\n________________________________________________________________\n');
        %fprintf(fileID, 'Iteration %d\n', k);
        disp(['Iteration ' num2str(k)]);  

        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        %fprintf(fileID, 'y:\n%s\n', mat2str(y));

        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E, fileID);
        %fprintf(fileID, 'x_star:\n%s\n', mat2str(x_star));

        % b2) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b, fileID);
        %fprintf(fileID, 'grad_lambda:\n%s\n', mat2str(grad_lambda));
        
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        %fprintf(fileID, 'lambda_new:\n%s\n', mat2str(lambda_new));

        
        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        %fprintf(fileID, 'v:\n%s\n', mat2str(v));

        
        % Update lambda
        lambda = lambda_new;

        % Stopping criterion
        if norm(grad_lambda) < epsilon
            %fprintf(fileID, 'Convergence reached at iteration %d.\n', k);
            break;
        end
        
        % Update theta
        theta = 2 / (k + 2);
        %fprintf(fileID, 'updated theta at the end of the cycle:\n%s\n', mat2str(theta));
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    %fprintf(fileID, 'Fast gradient method completed.\n');
end

function lambda_diff = compute_lambda_diff(E, lambda, i, fileID)
    %fprintf(fileID, 'Computing lambda diff for arc %d\n', i);
    %fprintf(fileID, 'lambda is:\n%s\n', mat2str(lambda));
        
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    node_start = find(E(:, i) == 1);  % Outgoing node
    node_end = find(E(:, i) == -1);   % Incoming node

    % node_start and node_end are expected to be single double variables; 
    % however, this implementation accommodates the possibility of a vector 
    % being returned by the find method.
    node_start_lambda_val = 0;
    node_end_lambda_val = 0;

    %fprintf(fileID, 'node_start:\n%s\n', mat2str(node_start));
    if isvector(node_start) && length(node_start) > 1
        disp('node_start is a vector of length')
        disp(length(node_start))
        %fprintf(fileID, 'node_start is a vector\n');
        for idx = 1:length(node_start)
            node_start_lambda_val = node_start_lambda_val + lambda(node_start(idx));
        end
    else
        node_start_lambda_val = lambda(node_start);
    end
    %fprintf(fileID, 'node_start_lambda_val:\n%s\n', mat2str(node_start_lambda_val));

    %fprintf(fileID, 'node_end:\n%s\n', mat2str(node_end));
    if isvector(node_end) && length(node_end) > 1
        disp('node_end is a vector of length')
        disp(length(node_end))
        %fprintf(fileID, 'node_end is a vector\n');
        for idx = 1:length(node_end)
            node_end_lambda_val = node_end_lambda_val + lambda(node_end(idx));
        end    
    else
        node_end_lambda_val = lambda(node_end);
    end    
    %fprintf(fileID, 'node_end_lambda_val:\n%s\n', mat2str(node_end_lambda_val));

    lambda_diff = node_start_lambda_val - node_end_lambda_val;
    %fprintf(fileID, 'lambda_diff:\n%s\n', mat2str(lambda_diff));
end

function x_star = solve_primal_subproblem(q, u, lambda, Q, mu, E, fileID)
    disp("Solving primal subproblem");
    %fprintf(fileID, 'Solving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        lambda_diff = compute_lambda_diff(E, lambda, i, fileID);
        %fprintf(fileID, 'lambda_diff for arc %d:\n%s\n', i, mat2str(lambda_diff));
        
        % Compute the unconstrained stationary point
        x_ij = -(q(i) + lambda_diff) / (2 * (Q(i) + mu));
        %fprintf(fileID, 'x_ij for arc %d:\n%s\n', i, mat2str(x_ij));
        
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
        %fprintf(fileID, 'x_star at index %d:\n%s\n', i, mat2str(x_star(i)));
    end
end

function grad_lambda = compute_gradient(E, x_star, b, fileID)
    disp('Computing gradient');
    %fprintf(fileID, 'Computing gradient.\n');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
    %fprintf(fileID, 'grad_lambda:\n%s\n', mat2str(grad_lambda));
end
