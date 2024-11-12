%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%SAME AS MAIN START%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
folderPath = '../instances generation/A gridGraph'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%Read the FIRST file (the 1 here), can change this index if you prefer
fileIndex = 1;
% Values for the generation of Q
alpha = 100;
p = 0.3;

fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
[Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%SAME AS MAIN END%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Set solver options 
ops = sdpsettings('solver', 'sdpt3', 'verbose', 2); % Set verbose option to 1

% Define decision variable using sdpvar
x = sdpvar(size(E, 2), 1); % Decision variable vector for flows

% Ensure other vectors are properly formatted
b = sparse(b); % Convert b to sparse for memory efficiency
u = sparse(u(:)); % Convert u to column vector and make sparse

% Define the constraints
fprintf('Declaration of flow_balance_constraint \n'); 
flow_balance_constraint = (E * x == b); % Flow balance constraints
fprintf('Declaration of bounds_constraint \n'); 
bounds_constraint = [0 <= x, x <= u];    % Bounds on flow variables
fprintf('Concatenation of constraints \n'); 
constraints = [flow_balance_constraint; bounds_constraint]; % Vertically concatenate constraints

fprintf('Declaration of objective functions\n'); 
% Define the objective function
objective = x' * Q * x + q * x; % Define the objective function

% Solve the problem
fprintf('Starting optimization process...\n'); 
problem = optimize(constraints, objective, ops);
fprintf('Optimization process completed.\n'); 

objective_value = double(objective); % Convert sdpvar to numeric
writematrix(objective_value, 'objective_value_solver.txt', 'Delimiter', 'space'); % Save objective to file