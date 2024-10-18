function L = calculate_lipschitz_constant(E, Q, mu)
    % Approximate the spectral norm of E using power iteration
    spectral_norm_E = norm(E);
    
    % Calculate the maximum eigenvalue of Q + mu*I
    max_eigenvalue_Q_mu = max(diag(Q)) + mu;
    
    % The Lipschitz constant L is the product of the spectral norm of E
    % and the maximum eigenvalue of Q + mu*I
    L = spectral_norm_E * max_eigenvalue_Q_mu;
end

% Function to save the Lipschitz constant
function save_lipschitz_constant(L, filename)
    save(filename, 'L', '-mat');
end

% Function to load the Lipschitz constant
function L = load_lipschitz_constant(filename)
    if isfile(filename)
        data = load(filename, '-mat');
        L = data.L;
    else
        error('File does not exist: %s', filename);
    end
end

folderPath = '../instances generation (fortran)'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 1;

fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[E, q, u, b, Q] = generate_data_from_file(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));

fprintf('Converting E and Q to sparse matrices\n');
E_sparse = sparse(E);
Q_sparse = sparse(Q);

fprintf('Initializing dual variables and parameters.\n');
% Initialize dual variables
lambda = zeros(size(b)); % Dual variable
mu = 1e-3; % Smoothing parameter
epsilon = 1e-6; % Stopping tolerance
max_iter = 1000; % Maximum number of iterations

% finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
% Derive the filename for saving/loading the Lipschitz constant
lipschitz_filename = fullfile(folderPath, [allFilesInInstancesFolder(fileIndex).name, '_lipschitz.mat']);
% Check if the Lipschitz constant file exists and load it, otherwise calculate and save it
if isfile(lipschitz_filename)
    fprintf('Loading Lipschitz constant from file: %s\n', lipschitz_filename);
    L = load_lipschitz_constant(lipschitz_filename);
else
    fprintf('Calculating Lipschitz constant.\n');
    L = calculate_lipschitz_constant(E, Q, mu);
    fprintf('Saving Lipschitz constant to file: %s\n', lipschitz_filename);
    save_lipschitz_constant(L, lipschitz_filename);
end

% Step size
t = 1/L; % Step size, where L is the Lipschitz constant

fprintf('Starting fast gradient method.\n');
% Call the fast gradient method
[lambda_opt, history] = fast_gradient_method(E_sparse, q, u, b, Q_sparse, mu, max_iter, epsilon, t);

fprintf('Plotting the convergence of the Lagrangian.\n');
% Plot the convergence of the Lagrangian
figure;
plot(1:length(history), history);
xlabel('Iteration');
ylabel('Lagrangian Value');
title('Convergence of the Lagrangian Dual Problem');
