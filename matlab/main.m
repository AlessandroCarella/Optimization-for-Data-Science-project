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

function plotGradientNorms(grad_norms)
    % Function to plot the gradient norms
    figure;
    plot(1:length(grad_norms), grad_norms, '-o');
    xlabel('Iteration');
    ylabel('Norm of Gradient');
    title('Norm of Gradient over Iterations');
    grid on;
end

function plotYValues(y_values, max_iter)
    % Function to plot y values over iterations
    figure;
    plot(1:max_iter, y_values);
    xlabel('Iteration');
    ylabel('y values');
    title('Evolution of y over time');
    grid on;
end

function plotGradientNormsLogScale(grad_norms)
    % Function to plot the gradient norms on a logarithmic scale
    figure;
    semilogy(1:length(grad_norms), grad_norms, '-o');
    xlabel('Iteration');
    ylabel('Norm of Gradient (Log Scale)');
    title('Norm of Gradient over Iterations (Logarithmic Scale)');
    grid on;
end

function plotLagrangianValues(lagrangian_values)
    figure;
    plot(1:length(lagrangian_values), lagrangian_values);
    xlabel('Iteration');
    ylabel('Lagrangian Value');
    title('Convergence of the Lagrangian Dual Problem');
end

% Values to choose
fileIndex = 1; % Read the FIRST file (the 1 here), can change this index if you prefer
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
    % Values for the generation of Q
alpha = 100;
p = 0.3;

logFileName = sprintf('log_fast_gradient_method_%d.txt', fileIndex);

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

disp('Creating data:');
disp(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);

%mu
mu = compute_mu(u, epsilon);

% Step size
lipschitzConstant = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder);
t = 1/(lipschitzConstant); 

disp('Starting fast gradient method.');
[lambda_opt, grad_norms, lagrangian_values] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, t);

plotLagrangianValues(lagrangian_values)
plotGradientNorms(grad_norms)
plotGradientNormsLogScale(grad_norms)
