%%%%%%%%%%%%%%%%%%SOLVER INSTALLATION%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % go to https://it.mathworks.com/matlabcentral/fileexchange/52848-matlab-support-for-mingw-w64-c-c-fortran-compiler
% % download and install the matlab C compiler extension
% % run the following 2 commands
% copyfile(fullfile(matlabroot,'extern','examples','mex','yprime.c'),'.','f')
% mex -setup

% % go to https://github.com/sqlp/sdpt3
% % download the zip of the project
% % extract the zip in the matlab folder
% % open and run (in matlab) the file named install_sdpt3.m

% % then run the following to check the installation
% urlwrite('https://github.com/yalmip/yalmip/archive/master.zip','yalmip.zip');
% unzip('yalmip.zip','yalmip')
% addpath(genpath([pwd filesep 'yalmip']));
% savepath

% % you can now test if the solver has been correctly installed
% % by running the following line of code
% yalmiptest('sdpt3')
%%%%%%%%%%%%%%%%%%END SOLVER INSTALLATION%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%DATA LOAD (SAME AS MAIN)%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Parameters
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
% Values for the generation of Q
alpha = 100;
p = 0.3;

% Problem files (absolute path for the 2 working machines) %TODO update to dynamic for files iteration
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/goto8_8_1.dmx";
% problemMdxFilePath = "/Users/simonaminelli/Desktop/UniPi/Optimization/progetto/oppimizascion/instances generation/B goto/dmx/AAA.dmx";

% problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\goto8_8_1.dmx";
problemMdxFilePath = "C:\Users\alex1\Desktop\oppimizascion\instances generation\B goto\dmx\AAA.dmx";

disp('Loading data from:');
disp(problemMdxFilePath);
[Q, q, E, u, b] = get_problem_data(problemMdxFilePath, alpha, p);
%%%%%%%%%%%%%%%%%%%SAME AS MAIN END%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%SOLVER CALL%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Set solver options 
ops = sdpsettings('solver', 'sdpt3');
% ops = sdpsettings('solver', 'quadprog');
% ops = sdpsettings('solver', 'linprog');
% ops = sdpsettings('solver', 'fmincon');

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
disp (objective_value)