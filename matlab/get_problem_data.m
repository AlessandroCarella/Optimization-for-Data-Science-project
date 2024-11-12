function [Q, q, E, u, b] = get_problem_data(file_name, alpha, p)
    % This function reads a file containing graph data and extracts
    % information about nodes, arcs, capacities, and costs.
    %
    % Inputs:
    %   file_name - A string representing the path to the input file
    %               containing the graph data in a specific format.
    %   alpha     - A scaling factor used in the random value generation (for generating Q)
    %   p         - A proportion (between 0 and 1) indicating the fraction of diagonal entries to set to zero (for generating Q)
    %
    % Outputs:
    %   nodes_number - The total number of nodes in the graph.
    %   arcs_number - The total number of arcs in the graph.
    %   u - A vector containing the maximum capacities of the arcs.
    %   b - A vector representing the supply values for each node.
    %   q - A vector containing the costs associated with each arc.
    %   edges - A cell array where each element is a 2-element vector
    %           representing an edge (from_node, to_node).
    %   from_ - A vector of from node IDs for each arc.
    %   to_ - A vector of to node IDs for each arc.

    % Initialize output variables
    nodes_number = 0; % Number of nodes
    arcs_number = 0;  % Number of arcs
    u = [];           % Capacity of arcs
    b = [];           % Supply vector for nodes
    q = [];           % Cost associated with arcs
    from_ = [];      % Array of from nodes
    to_ = [];        % Array of to nodes
    edges = {};      % Cell array to store edges

    % Open the specified file for reading
    fid = fopen(file_name, 'r');
    if fid == -1
        error('Could not open the file.'); % Error handling for file opening
    end
    
    % Read the file line by line until the end
    while ~feof(fid)
        line = fgetl(fid); % Read a line from the file
        parts = strsplit(line); % Split the line into parts
        
        if ~isempty(parts)
            if strcmp(parts{1}, 'p')  % Read number of nodes and arcs
                nodes_number = str2double(parts{3}); % Set number of nodes
                arcs_number = str2double(parts{4});  % Set number of arcs
                b = zeros(1, nodes_number); % Initialize supply vector with zeros
            elseif strcmp(parts{1}, 'n') % Read node supply information
                node_id = str2double(parts{2}); % Node ID
                supply = str2double(parts{3});   % Supply value
                b(node_id) = supply; % Assign supply value to corresponding node
            elseif strcmp(parts{1}, 'a') % Read arc information
                from_node = str2double(parts{2}); % From node ID
                to_node = str2double(parts{3});   % To node ID
                max_capacity = str2double(parts{5}); % Maximum capacity of the arc
                cost = str2double(parts{6});       % Cost of the arc
                from_ = [from_, from_node]; % Append from_node
                to_ = [to_, to_node];       % Append to_node
                u = [u, max_capacity];      % Append capacity
                q = [q, cost];             % Append cost
                edges{end+1} = [from_node, to_node]; % Append edge
            end
        end
    end
    
    fclose(fid); % Close the file after reading

    % Ensure b is a column vector nX1 instead of 1Xn
    b = b(:);
    
    E = build_incidence_matrix(from_, to_, nodes_number, arcs_number);
    Q = generate_Q (alpha, u, q, arcs_number, p);
end

function E = build_incidence_matrix(from_, to_, nodes_number, arcs_number)
    % BUILD_INCIDENCE_MATRIX Constructs the node-arc incidence matrix for a directed graph.
    %
    % Inputs:
    %   from_        - A vector of from node IDs for each arc (length: arcs_number).
    %   to_          - A vector of to node IDs for each arc (length: arcs_number).
    %   nodes_number  - The total number of nodes in the graph.
    %   arcs_number   - The total number of arcs in the graph.
    %
    % Outputs:
    %   E            - A matrix of size (nodes_number x arcs_number) representing
    %                  the incidence matrix, where:
    %                  - E(i, j) = -1 if arc j exits node i
    %                  - E(i, j) = 1 if arc j enters node i
    %                  - E(i, j) = 0 otherwise

    % Initialize the incidence matrix E with zeros
    E = sparse(nodes_number, arcs_number);
    
    % Populate the incidence matrix
    for j = 1:arcs_number
        from_node = from_(j); % Get the from node for arc j
        to_node = to_(j);     % Get the to node for arc j
        
        % Update the incidence matrix:
        % USCENTI - ENTRANTI
        % ARCS THAT EXIT FROM THE NODE HAVE A VALUE OF 1
        E(from_node, j) = 1; % Arc exits from the from_node
        % ARCS THAT ENTERS INTO THE NODE HAVE A VALUE OF -1
        E(to_node, j) = -1;    % Arc enters into the to_node
    end
end

function Q = generate_Q(alpha, u, q, dimension, p, seed)
    % INPUTS:
    % alpha     - A scaling factor used in the random value generation
    % u         - A vector of denominators for scaling the q values
    % q         - A vector of values used to generate the diagonal of Q
    % dimension  - The size of the Q matrix (dimension x dimension)
    % p         - A proportion (between 0 and 1) indicating the fraction of diagonal entries to set to zero
    % seed      - (Optional) An integer to set the random seed for reproducibility

    % Set the random seed for reproducibility
    if nargin < 6  % Check if seed is provided
        seed = 0;  % Default seed value
    end
    rng(seed); % Set the random seed

    % Initialize a diagonal vector for the Q matrix
    Q_diag = sparse(dimension, 1);
    
    for i = 1:dimension
        % Generate a random value based on the input parameters
        Q_i = abs(rand() * (q(i) / u(i) * alpha) * 2 - (q(i) / u(i) * alpha));
        
        %Q_i = min(abs(rand() * (q(i) / u(i) * alpha) * 2 - (q(i) / u(i) * alpha)), max(u));
        Q_diag(i) = Q_i; % Store the generated value in the diagonal vector
    end
    
    % Create a zero matrix of size 'dimension'
    Q = sparse(dimension, dimension); 
    Q(1:dimension+1:end) = Q_diag; % Fill the diagonal of Q with the generated values
    
    % Determine the number of entries to set to zero
    num_entrate_zero = round(p * dimension);
    % Get random indices for zeroing out the diagonal entries
    indexes_of_zeros = randperm(dimension, num_entrate_zero); 
    
    for idx = indexes_of_zeros
        Q(idx, idx) = 0; % Set the selected diagonal entries to zero
    end
    
    % Return the Q matrix
end
