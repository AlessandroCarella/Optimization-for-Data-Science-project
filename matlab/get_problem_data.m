function [Q, q, E, u, b] = get_problem_data(file_name, alpha, rho)
    nodes_number = 0; % Number of nodes
    arcs_number = 0;  % Number of arcs
    u = [];           % Capacity of arcs
    b = [];           % Supply vector for nodes
    q = [];           % Cost associated with arcs
    from_ = [];      % Array of from nodes
    to_ = [];        % Array of to nodes
    edges = {};      % Cell array to store edges

    fid = fopen(file_name, 'r');
    
    while ~feof(fid)
        line = fgetl(fid);
        parts = strsplit(line);
        
        if ~isempty(parts)
            if strcmp(parts{1}, 'p')  % Number of nodes and arcs
                nodes_number = str2double(parts{3});
                arcs_number = str2double(parts{4});
                
                b = zeros(1, nodes_number);
            
            elseif strcmp(parts{1}, 'n') % Node supply information
                node_id = str2double(parts{2});
                supply = str2double(parts{3});
                
                b(node_id) = supply; 

            elseif strcmp(parts{1}, 'a') % Arc information
                from_node = str2double(parts{2});
                to_node = str2double(parts{3});
                max_capacity = str2double(parts{5}); 
                cost = str2double(parts{6});
                
                from_ = [from_, from_node];
                to_ = [to_, to_node];
                u = [u, max_capacity];
                q = [q, cost];
                edges{end+1} = [from_node, to_node]; 
            end
        end
    end
    
    fclose(fid);

    % column vector nX1
    b = b(:);
    
    E = build_incidence_matrix(from_, to_, nodes_number, arcs_number);
    Q = generate_Q (alpha, u, q, arcs_number, rho);
end

function E = build_incidence_matrix(from_, to_, nodes_number, arcs_number)
    E = sparse(nodes_number, arcs_number);
    
    for j = 1:arcs_number
        from_node = from_(j);
        to_node = to_(j);
        
        E(from_node, j) = 1;
        E(to_node, j) = -1;
    end
end

function Q = generate_Q(alpha, u, q, dimension, rho, seed)
    % Set random seed
    if nargin < 6
        seed = 0;
    end
    rng(seed); 

    % Diagonal vector for Q
    Q_diag = sparse(dimension, 1);
    
    for i = 1:dimension
        % Random value based on q, u, alpha
        Q_diag(i) = abs(rand() * (q(i) / u(i) * alpha) * 2 - (q(i) / u(i) * alpha));
    end
    
    Q = sparse(dimension, dimension); 
    Q(1:dimension+1:end) = Q_diag; % Fill the diagonal of Q with the generated values
    
    % Number of entries to set to zero
    num_entrate_zero = round(rho * dimension);
    
    indexes_of_zeros = randperm(dimension, num_entrate_zero); 
    for idx = indexes_of_zeros
        Q(idx, idx) = 0;
    end
end
