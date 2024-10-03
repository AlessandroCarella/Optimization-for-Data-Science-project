% Function to print the file name and matrix data
function printFileData(fileName, matrix, numNodes, numArcs)
    disp(['File: ', fileName]); % Display file name
    disp('Matrix:'); % Display matrix label
    disp(matrix); % Display matrix
    disp(['Number of Nodes: ', num2str(numNodes)]); % Display number of nodes
    disp(['Number of Arcs: ', num2str(numArcs)]); % Display number of arcs
end

folderPath = '../instances generation (fortran)'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

%                                                                      Read the FIRST file (the 1 here), can change this index if you prefer
[matrix, numNodes, numArcs] = readVectorFromFile(fullfile(folderPath, allFilesInInstancesFolder(1).name));

% Print the info of the file
printFileData(allFilesInInstancesFolder(1).name, matrix, numNodes, numArcs);


% Define additional variables for optimization
Q = diag(ones(numArcs, 1)); % Example: identity matrix for Q
q = zeros(numArcs, 1); % Example: zero vector for q
b = zeros(numNodes, 1); % Example: zero vector for b
u = ones(numArcs, 1) * 10000; % Example: upper bounds for x

lambda = zeros(size(b)); % Dual variables
mu = 0.1; % Smoothing parameter

% Call optimization function
[optimalFlow, optimalCost] = optimizeFlow(Q, q, matrix, b, u, lambda, mu);
disp(['Optimal Flow: ', num2str(optimalFlow)]);
disp(['Optimal Cost: ', num2str(optimalCost)]);