function [matrix, numNodes, numArcs] = readVectorFromFile(fileName)
    %% Load and return matrix and additional info from .dmx file
    fileID = fopen(fileName, 'r');
    matrix = []; % Initialize matrix
    numNodes = 0; numArcs = 0; % Initialize additional info

    while ~feof(fileID) % Loop until end of file
        line = fgetl(fileID); % Read line
        if startsWith(line, 'p')
            parts = strsplit(line);
            numNodes = str2double(parts(3));
            numArcs = str2double(parts(4));
        elseif startsWith(line, 'a')
            parts = strsplit(line);
            % Append the arc data to the matrix
            matrix = [matrix; str2double(parts(2:5))]; % Store (from, to, capacity, cost)
        end
    end
    fclose(fileID); % Close the file
end