%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%SAME AS MAIN START%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Values to choose
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
    % Values for the generation of Q
alpha = 100;
p = 0.3;
beta = 0.5;

% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion-main/instances generation/B goto/dmx/goto8_8_1.dmx";
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion-main/instances generation/B goto/dmx/AAA.dmx";

problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\goto8_8_1.dmx";
problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\AAA.dmx";

disp('Loading data:');
disp(problemMdxFilePath);
[Q, q, E, u, b] = get_problem_data(problemMdxFilePath, alpha, p);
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