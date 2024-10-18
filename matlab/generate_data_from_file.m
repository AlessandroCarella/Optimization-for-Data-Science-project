function [E, q, u, b, Q] = generate_data_from_file(filename)
    fprintf('Opening file: %s\n', filename);
    % Open the file
    fid = fopen(filename, 'r');
    
    % Initialize variables
    arcs = [];
    costs = [];
    capacities = [];
    nodes = [];
    
    % Read the file line by line
    while ~feof(fid)
        line = fgetl(fid);
        if startsWith(line, 'a')
            % Parse arc data
            data = sscanf(line, 'a %d %d %d %d %d');
            arcs = [arcs; data(1:2)'];
            costs = [costs; data(4)];
            capacities = [capacities; data(5)];
        elseif startsWith(line, 'n')
            % Parse node data
            data = sscanf(line, 'n %d %d');
            nodes = [nodes; data'];
        end
    end
    
    % Close the file
    fclose(fid);
    fprintf('File closed: %s\n', filename);
    
    % Number of nodes and arcs
    numNodes = max(nodes(:, 1));
    numArcs = size(arcs, 1);
    
    % Initialize matrices
    E = zeros(numNodes, numArcs);
    q = costs;
    u = capacities;
    b = zeros(numNodes, 1);
    
    % Fill the incidence matrix E
    for i = 1:numArcs
        fromNode = arcs(i, 1);
        toNode = arcs(i, 2);
        E(fromNode, i) = -1;
        E(toNode, i) = 1;
    end
    
    % Fill the vector b
    for i = 1:size(nodes, 1)
        nodeIndex = nodes(i, 1);
        b(nodeIndex) = nodes(i, 2);
    end
    
    % Generate Q as a diagonal matrix with non-negative values
    Q = diag(max(0, rand(numArcs, 1))); % Example: random non-negative values
    fprintf('Data generation from file completed.\n');
end
