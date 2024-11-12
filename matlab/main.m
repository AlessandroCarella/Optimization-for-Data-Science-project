function mu = compute_mu(u, epsilon)
    % This function calculates the value of mu based on the input vector u and tolerance epsilon.
    % Inputs:
    %   u - the vector of values
    %   epsilon - the tolerance
    % Output:
    %   mu - the calculated value of mu
    
    % Calculate K = ||u||_2^2 (the squared 2-norm of the vector u)
    K = norm(u, 2)^2;
    
    % Calculate mu using the formula: mu = epsilon / (2 * K)
    mu = epsilon / (2 * K);
end

function L = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder)
    % finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
    % Derive the filename for saving/loading the Lipschitz constant
    lipschitz_filename = fullfile(folderPath, [allFilesInInstancesFolder(fileIndex).name, '_lipschitz.mat']);
    % Check if the Lipschitz constant file exists and load it, otherwise calculate and save it
    if isfile(lipschitz_filename)
        disp('Loading Lipschitz constant from file:');
        disp(lipschitz_filename);

        data = load(lipschitz_filename, '-mat');
        L = data.L;
    else
        disp('Calculating Lipschitz constant.');
        
        L = ((normest(E))^2)/mu;

        disp('Saving Lipschitz constant to file');
        save(lipschitz_filename, 'L', '-mat');
    end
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

% Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 1;
% Initialize dual variables
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
% Values for the generation of Q
alpha = 100;
p = 0.3;

logFileName = sprintf('log_fast_gradient_method_%d.txt', fileIndex);
fileID = fopen(logFileName, 'w');

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

disp('Reading data from file:');
disp(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
%fprintf(fileID, 'Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);
lambda = zeros(size(b)); % Dual variable

% Convert Q and E to full matrices
Q_full = full(Q);
E_full = full(E);

%fprintf(fileID, 'E:\n%s\n', mat2str(E_full));
%fprintf(fileID, 'Q:\n%s\n', mat2str(Q_full));
%fprintf(fileID, 'u:\n%s\n', mat2str(u));
%fprintf(fileID, 'b:\n%s\n', mat2str(b));
%fprintf(fileID, 'q:\n%s\n', mat2str(q));

mu = compute_mu(u, epsilon);
%fprintf(fileID, 'mu: %.30f\n', mu);

% Step size
lipschitzConstant = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder);
%fprintf(fileID, 'Lipschitz Constant: %.30f\n', lipschitzConstant);

t = 1/(lipschitzConstant); 
%fprintf(fileID, 'Step size t: %.30f\n', t);

disp('Starting fast gradient method.');
%fprintf(fileID, 'Starting fast gradient method.\n');
% Call the fast gradient method
[lambda_opt, grad_norms, y_values] = fast_gradient_method_no_file_prints(E, q, u, b, Q, mu, max_iter, epsilon, t, fileID);
%fprintf(fileID, 'Optimal lambda: %s\n', mat2str(lambda_opt));

% Plotting the gradient norms
figure;
plot(1:length(grad_norms), grad_norms, '-o');
xlabel('Iteration');
ylabel('Norm of Gradient');
title('Norm of Gradient over Iterations');
grid on;

% Plot y over time (example after calling the function)
figure;
plot(1:max_iter, y_values);  % Plot each component of y over iterations
xlabel('Iteration');
ylabel('y values');
title('Evolution of y over time');
grid on;

x = sparse(length(q), 1);

for i = 1:length(q)
    x(i) = -(q(i) + compute_lambda_diff(E, lambda_opt, i, fileID)) / (2 * (Q(i) + mu));
end

% % Save the vector x to a text file
% fileName = sprintf('AAA_fast_gradient_method_file_index_%d.txt', fileIndex);
% writematrix(full(x), fileName, 'Delimiter', 'space');
%fprintf(fileID, 'value of x:\n%s\n', mat2str(full(x)));

% % Save the objective function value to a txt file
objective = x' * Q * x + q * x; % Define the objective function
objective_value = double(objective); % Convert sdpvar to numeric
writematrix(objective_value, 'objective_value_main.txt', 'Delimiter', 'space'); % Save objective to file
%fprintf(fileID, 'value of the objective function (x'' * Q * x + q * x): %.30f\n', objective_value);

% Close the file
fclose(fileID);