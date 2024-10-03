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
