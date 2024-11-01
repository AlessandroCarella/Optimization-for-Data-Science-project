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
        fprintf('Loading Lipschitz constant from file: %s\n', lipschitz_filename);
        data = load(lipschitz_filename, '-mat');
        L = data.L;
    else
        fprintf('Calculating Lipschitz constant.\n');
        
        L = ((normest(E))^2)/mu;

        fprintf('Saving Lipschitz constant to file: %s\n', lipschitz_filename);
        save(lipschitz_filename, 'L', '-mat');
    end
end

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 3;

alpha = 100;
p = 0.3;

fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);

fprintf('Initializing dual variables and parameters.\n');
% Initialize dual variables
lambda = zeros(size(b)); % Dual variable
epsilon = 1e-6; % Stopping tolerance
max_iter = 100; % Maximum number of iterations

mu = compute_mu(u, epsilon);

% Step size
lipschitzConstant = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder);
t = 1/lipschitzConstant; 

fprintf('Starting fast gradient method.\n');
% Call the fast gradient method
lambda_opt = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t);

fprintf('Optimal lambda: %s\n', mat2str(lambda_opt));

function lambda_diff = compute_lambda_diff(E, lambda, i)
    % Find the nodes associated with arc i using the incidence matrix E
    % node_start = node where the arc leaves (E(node_start, i) = -1)
    % node_end = node where the arc enters (E(node_end, i) = 1)
    node_start = find(E(:, i) == -1);  % Outgoing node
    node_end = find(E(:, i) == 1);     % Incoming node
    
    % Compute the dual variable difference (lambda_i - lambda_j)
    lambda_diff = lambda(node_start) - lambda(node_end);
end

x = sparse(length(q), 1);

for i = 1:length(q)
    x(i) = -(q(i) + compute_lambda_diff(E, lambda_opt, i)) / (2 * (Q(i) + mu));
end

% Save the vector x to a text file
fileName = sprintf('AAA_fast_gradient_method_file_index_%d.txt', fileIndex);
writematrix(full(x), fileName, 'Delimiter', 'space');

objective = x' * Q * x + q * x; % Define the objective function
objective_value = double(objective); % Convert sdpvar to numeric
writematrix(objective_value, 'objective_value_main.txt', 'Delimiter', 'space'); % Save objective to file