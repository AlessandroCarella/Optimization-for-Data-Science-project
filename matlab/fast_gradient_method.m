function [lambda_opt, grad_norms] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t, fileID)
    fprintf(fileID, 'Initializing fast gradient method.\n');
    % Initialization
    grad_norms = zeros(max_iter, 1); % Initialize array to store gradient norms

    lambda = zeros(size(b));
    lambda = lambda(:);
    theta = 1;
    v = lambda;

    fprintf(fileID, 'lambda:\n%s\n', mat2str(lambda));
    fprintf(fileID, 'theta:\n%.30f\n', theta);
    fprintf(fileID, 'v:\n%s\n', mat2str(v));
    
    % Start iterations
    for k = 1:max_iter
        fprintf(fileID, '\n________________________________________________________________\n');
        fprintf(fileID, 'Iteration %d\n', k);
        disp(['Iteration ' num2str(k)]);  

        % a) Extrapolated point y_k
        y = (1 - theta) * lambda + theta * v;
        fprintf(fileID, 'y:\n%s\n', mat2str(y));

        % b1) Solve primal subproblem
        x_star = solve_primal_subproblem(q, u, y, Q, mu, E, fileID);
        fprintf(fileID, 'x_star:\n%s\n', mat2str(x_star));

        % b2) Compute gradient
        grad_lambda = compute_gradient(E, x_star, b, fileID);
        fprintf(fileID, 'grad_lambda:\n%s\n', mat2str(grad_lambda));
        
        % b) Update lambda using the gradient
        lambda_new = y - (t * grad_lambda);
        fprintf(fileID, 'lambda_new:\n%s\n', mat2str(lambda_new));

        % c) Update auxiliary variable v
        v = lambda + (1/theta) * (lambda_new - lambda);
        fprintf(fileID, 'v:\n%s\n', mat2str(v));

        % Update lambda
        lambda = lambda_new;

        fprintf(fileID, 'grad_lambda:\n%s\n', mat2str(grad_lambda));
        fprintf(fileID, 'norm(grad_lambda):\n%s\n', mat2str(norm(grad_lambda)));
        grad_norms(k) = norm(grad_lambda); % Store the norm of the gradient
        % Stopping criterion
        if norm(grad_lambda) < epsilon
            fprintf(fileID, 'Convergence reached at iteration %d.\n', k);
            break;
        end
        
        % Update theta
        theta = 2 / (k + 2);
        fprintf(fileID, 'updated theta at the end of the cycle:\n%s\n', mat2str(theta));
    end
    
    lambda_opt = lambda; % Return the optimal dual variable
    fprintf(fileID, 'Fast gradient method completed.\n');
end

% TODO, the matrix E is always the same, that means that the result of the operatins
% node_start = find(E(:, i) == 1);  % Outgoing node
% node_end = find(E(:, i) == -1);   % Incoming node
% are always the same for different values of i
% instead of finding them at each operation store them in a file related to 
% the input file from which the matrices are computed and get the values
% from that file
function y_diff = compute_y_diff(E, y, i, fileID)
    fprintf(fileID, '\tComputing y diff for arc %d\n', i);
    fprintf(fileID, '\ty is:\n\t%s\n', mat2str(y));
        
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    fprintf(fileID, '\tE(:,i) for arc %d:\n\t%s\n\n', i, mat2str(E(:, i)));
    fprintf(fileID, '\tE(:, i) == 1 for arc %d:\n\t%s\n', i, mat2str(E(:, i) == 1));
    fprintf(fileID, '\tE(:, i) == -1 for arc %d:\n\t%s\n\n', i, mat2str(E(:, i) == -1));
    fprintf(fileID, '\tfind(E(:, i) == 1) for arc %d:\n\t%s\n', i, mat2str(find(E(:, i) == 1)));
    fprintf(fileID, '\tfind(E(:, i) == -1) for arc %d:\n\t%s\n\n', i, mat2str(find(E(:, i) == -1)));
    node_start = find(E(:, i) == 1);  % Outgoing node
    node_end = find(E(:, i) == -1);   % Incoming node

    % node_start and node_end are expected to be single double variables; 
    % however, this implementation accommodates the possibility of a vector 
    % being returned by the find method.
    node_start_y_val = 0;
    node_end_y_val = 0;

    fprintf(fileID, '\tnode_start:\n\t%s\n', mat2str(node_start));
    if isvector(node_start) && length(node_start) > 1
        disp('node_start is a vector of length')
        disp(length(node_start))
        fprintf(fileID, '\tnode_start is a vector\n');
        for idx = 1:length(node_start)
            node_start_y_val = node_start_y_val + y(node_start(idx));
        end
    else
        node_start_y_val = y(node_start);
    end
    fprintf(fileID, '\tnode_start_y_val:\n\t%s\n', mat2str(node_start_y_val));

    fprintf(fileID, '\tnode_end:\n\t%s\n', mat2str(node_end));
    if isvector(node_end) && length(node_end) > 1
        disp('node_end is a vector of length')
        disp(length(node_end))
        fprintf(fileID, '\tnode_end is a vector\n');
        for idx = 1:length(node_end)
            node_end_y_val = node_end_y_val + y(node_end(idx));
        end    
    else
        node_end_y_val = y(node_end);
    end    
    fprintf(fileID, '\tnode_end_y_val:\n\t%s\n', mat2str(node_end_y_val));

    y_diff = node_start_y_val - node_end_y_val;
end

function x_star = solve_primal_subproblem(q, u, y, Q, mu, E, fileID)
    disp("Solving primal subproblem");
    fprintf(fileID, '\tSolving primal subproblem.\n');
    % Initialize x_star
    x_star = zeros(size(q));
    % Ensure x_star is a column vector nX1 instead of 1Xn
    x_star = x_star(:);

    % Loop through all flow variables (arcs) to compute optimal x_star
    for i = 1:length(q)
        y_diff = compute_y_diff(E, y, i, fileID);
        fprintf(fileID, '\ty_diff for arc %d:\n\t%s\n', i, mat2str(y_diff));

        % Compute the unconstrained stationary point
        x_ij = -(q(i) + y_diff) / (2 * (full(Q(i,i)) + mu));
        fprintf(fileID, '\n\tx_ij for arc %d:\n\t%s\n', i, mat2str(x_ij));
        fprintf(fileID, '\tq(i) for arc %d:\n\t%s\n', i, mat2str(q(i)));
        fprintf(fileID, '\ty_diff for arc %d:\n\t%s\n', i, mat2str(y_diff));
        fprintf(fileID, '\tQ(i,i) for arc %d:\n\t%s\n', i, mat2str(full(Q(i,i))));
        fprintf(fileID, '\tmu for arc %d:\n\t%s\n', i, mat2str(mu));
        fprintf(fileID, '\n\tfunction:\n\tx_ij = -(q(i) + y_diff) / (2 * (Q(i) + mu));\n\n');
        
        % Project onto the feasible set (0 <= x_ij <= u_ij)
        x_star(i) = max(0, min(u(i), x_ij));
        fprintf(fileID, '\tu(i) at index %d:\n\t%s\n', i, mat2str(u(i)));
        fprintf(fileID, '\tx_star at index %d:\n\t%s\n\n', i, mat2str(x_star(i)));
    end
end

function grad_lambda = compute_gradient(E, x_star, b, fileID)
    disp('Computing gradient');
    fprintf(fileID, 'Computing gradient.\n');
    % Gradient of the Lagrangian with respect to lambda
    grad_lambda = E * x_star - b;
    fprintf(fileID, 'Gradient:\n%s\n', mat2str(grad_lambda));
end
