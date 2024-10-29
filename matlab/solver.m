%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%SAME AS MAIN START%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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
        L = data.L
    else
        fprintf('Calculating Lipschitz constant.\n');
        
        L = norm(E, 'fro')^2 + norm(Q, 'fro')^2 + mu


        fprintf('Saving Lipschitz constant to file: %s\n', lipschitz_filename);
        save(lipschitz_filename, 'L', '-mat');
    end
end

folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 2;

alpha = 100;
p = 0.3;

fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);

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
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%SAME AS MAIN END%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


ops = sdpsettings('solver', 'gurobi', 'gurobi.outputflag', 1);

% x = sdpvar(m, 1);
% objective = x' * Q * x + x' * q;
constraints = [E * x == b, 0 <= x, x <= u];

problem = optimize(constraints, objective, ops);

if problem == 0
    % Success
    solution = value(x);
    disp('Optimal solution found:');
    disp(solution);
    
    % Access Gurobi solution info
    gurobi_info = getgurobiinfo(problem);
    
    % Display additional information
    disp(['Number of iterations: ', num2str(gurobi_info.iteration)]);
    disp(['Objective value: ', num2str(value(objective))]);
    disp(['Solver status: ', gurobi_info.status]);
else
    disp('Solver failed to find an optimal solution.');
    disp(yalmiperror(problem)); % Displays the error message
end