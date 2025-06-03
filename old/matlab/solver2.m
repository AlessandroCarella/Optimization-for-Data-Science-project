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
% Ensure other vectors are properly formatted
b = sparse(b); % Convert b to sparse for memory efficiency
u = sparse(u(:)); % Convert u to column vector and make sparse

[n, ~] = size (E);
lambda = zeros(size(E, 2), 1);
mu = epsilon / (2 * norm(u, 2)^2);
L = normest (E)^2 / mu;
% t = 1/L;
t = 15;

for k = 1:max_iter
    disp ("iteration")
    disp (k)

    % STEP 1: Solve the primal problem (minimize in x with fixed lambda)
    x =  sdpvar (size(E,2), 1);
    
    objective_x = x' * Q * x + q * x + lambda' * (E*x - b) + mu * (x' * x);
    constraints = [0 <= x, x <=u];

    optimize(constraints, objective_x, sdpsettings('solver', 'sdpt3'));
    % optimize(constraints, objective_x, sdpsettings('solver', 'quadprog'));
    % optimize(constraints, objective_x, sdpsettings('solver', 'linprog'));
    % optimize(constraints, objective_x, sdpsettings('solver', 'fmincon'));

    x_val = value(x);

    disp ("function val");
    disp (double (objective_x))
    
    % STEP 2: Dual update (gradient ascent on lambda)
    grad_lambda = E * x_val -b;
    lambda = lambda + t * grad_lambda;

    % Convergence check
    if norm(grad_lambda) < epsilon
        break;
    end
end

objective_value = double(objective); % Convert sdpvar to numeric
disp (objective_value)