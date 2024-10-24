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

function L = get_lipschitz_constant(folderPath, fileIndex, E, Q, mu, allFilesInInstancesFolder)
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
        % Approximate the spectral norm of E using power iteration
        spectral_norm_E = norm(E);

        % Calculate the maximum eigenvalue of Q + mu*I
        max_eigenvalue_Q_mu = max(diag(Q)) + mu;
        
        % The Lipschitz constant L is the product of the spectral norm of E
        % and the maximum eigenvalue of Q + mu*I
        L = spectral_norm_E * max_eigenvalue_Q_mu;

        fprintf('Saving Lipschitz constant to file: %s\n', lipschitz_filename);
        save(lipschitz_filename, 'L', '-mat');
    end
end

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 1;

alpha = 100;
p = 0.3;

fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);


fprintf('Converting E and Q to sparse matrices\n');
E_sparse = sparse(E);
Q_sparse = sparse(Q);

fprintf('Initializing dual variables and parameters.\n');
% Initialize dual variables
lambda = zeros(size(b)); % Dual variable
epsilon = 1e-6; % Stopping tolerance
max_iter = 1000; % Maximum number of iterations

mu = compute_mu(u, epsilon);

% finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
L = get_lipschitz_constant(folderPath, fileIndex, E, Q, mu, allFilesInInstancesFolder);

% Step size
t = 1/L; % Step size, where L is the Lipschitz constant

fprintf('Starting fast gradient method.\n');
% Call the fast gradient method
lambda_opt = fast_gradient_method(E_sparse, q, u, b, Q_sparse, mu, max_iter, epsilon, t);

fprintf('Plotting the convergence of the Lagrangian.\n');
% Plot the convergence of the Lagrangian
figure;
plot(1:length(history), history);
xlabel('Iteration');
ylabel('Lagrangian Value');
title('Convergence of the Lagrangian Dual Problem');
