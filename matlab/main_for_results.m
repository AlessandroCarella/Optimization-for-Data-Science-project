function mu = compute_mu(u, epsilon)
    % This function calculates the value of mu based on the input vector u and tolerance epsilon.
    % Inputs:
    %   u - the vector of values
    %   epsilon - the tolerance
    % Output:
    %   mu - the calculated value of mu
    
    % Calculate K = ||u||_2^2 (the squared 2-norm of the vector u)
    K = norm(u, 2)^2;
    
    % Calculate mu using the formula: mu = epsilon / (2 * K)
    mu = epsilon / (2 * K);
end

function L = get_lipschitz_constant(E, mu, folderPath, fileIndex, allFilesInInstancesFolder)
    % finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
    % Derive the filename for saving/loading the Lipschitz constant
    lipschitz_filename = fullfile(folderPath, [allFilesInInstancesFolder(fileIndex).name, '_lipschitz.mat']);
    % Check if the Lipschitz constant file exists and load it, otherwise calculate and save it
    if isfile(lipschitz_filename)
        disp('Loading Lipschitz constant from file:');
        disp(lipschitz_filename);

        data = load(lipschitz_filename, '-mat');
        L = data.L;
    else
        disp('Calculating Lipschitz constant.');
        
        L = ((normest(E))^2)/mu;

        disp('Saving Lipschitz constant to file');
        save(lipschitz_filename, 'L', '-mat');
    end
end

function plotValues(data, x_label, y_label, plot_title, varargin)
    % Generalized function to plot data with optional logarithmic scaling.
    % Parameters:
    %   data: Array of y values to plot.
    %   x_label: Label for the x-axis.
    %   y_label: Label for the y-axis.
    %   plot_title: Title of the plot.
    %   varargin: Optional arguments for customization:
    %       - 'log': if true, plots on a logarithmic scale (default false).
    %       - 'lineStyle': specify line style (default '-o').

    % Parse optional arguments
    p = inputParser;
    addParameter(p, 'log', false, @islogical);
    addParameter(p, 'lineStyle', '-o', @ischar);
    parse(p, varargin{:});
    log_scale = p.Results.log;
    line_style = p.Results.lineStyle;
    
    % Create plot
    figure;
    x_values = 1:length(data);
    if log_scale
        semilogy(x_values, data, line_style);
    else
        plot(x_values, data, line_style);
    end
    xlabel(x_label);
    ylabel(y_label);
    title(plot_title);
    grid on;
end

mainFolderPath = '../instances generation/';
folders = {"A gridGraph", ...
            % Skipping those folders cause they have a lot of files in them
            % "B goto/dmx",... %"C gridgen/problems", "D netget/dmx/", 
            "E rmfgen"};

% Values to choose
epsilon = 1e-3; % Stopping tolerance
max_iter = 40000; % Maximum number of iterations
    % Values for the generation of Q
alpha = 100;
p = 0.3;

% File to log failures
failedLogFile = 'failed.txt';

for folderIndex = 1:length(folders)
    folderPath = fullfile(mainFolderPath, folders{folderIndex}); % Use fullfile for paths
    allDmxFilesInFolder = dir(fullfile(folderPath, '*.dmx'));
    
    for fileIndex = 1:length(allDmxFilesInFolder)
        filePath = fullfile(folderPath, allDmxFilesInFolder(fileIndex).name); % Use .name to access file name
        disp(['Processing file: ', filePath]);

        try
            disp('Loading data:');
            disp(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
            [Q, q, E, u, b] = get_problem_data(filePath, alpha, p);

            % Compute values for mu and lipschitz constant
            mu = compute_mu(u, epsilon);
            lipschitzConstant = get_lipschitz_constant(E, mu, folderPath, fileIndex, allDmxFilesInFolder);

            % Perform optimization
            disp('Starting fast gradient method.');
            [lambda_opt, grad_norms, lagrangian_values, t_values] = fast_gradient_method(E, q, u, b, Q, mu, max_iter, epsilon, lipschitzConstant);

            % Plot results
            % Plot gradient norms (linear scale)
            plotValues(grad_norms, 'Iteration', 'Norm of Gradient', 'Norm of Gradient over Iterations');
            % Plot gradient norms (logarithmic scale)
            plotValues(grad_norms, 'Iteration', 'Norm of Gradient (Log Scale)', 'Norm of Gradient over Iterations (Logarithmic Scale)', 'log', true);
            % Plot Lagrangian values
            plotValues(lagrangian_values, 'Iteration', 'Lagrangian Value', 'Convergence of the Lagrangian Dual Problem');
            % Plot step sizes
            plotValues(t_values, 'Iteration', 'Step size', 'Step size over Iterations');
            
            resultsFolderPath = 'results';
            infoString = sprintf('File Name: %s | Epsilon: %g | Max Iter: %d | Alpha: %g | p: %g | result_summary.txt', ...
                     fileName, epsilon, max_iter, alpha, p);

            % Save computed values and parameters
            resultsFile = fullfile(folderPath, infoString);
            fileID = fopen(resultsFile, 'a');
            fprintf(fileID, 'File: %s\n', allDmxFilesInFolder(fileIndex).name);
            fprintf(fileID, 'Lambda opt: %f\n', lambda_opt);
            fprintf(fileID, 'Objective Value: %f\n', lagrangian_values(end));
            fprintf(fileID, 'Parameters:\n');
            fprintf(fileID, '  epsilon: %f\n', epsilon);
            fprintf(fileID, '  max_iter: %d\n', max_iter);
            fprintf(fileID, '  alpha: %f\n', alpha);
            fprintf(fileID, '  p: %f\n', p);
            fprintf(fileID, 'Computed Values:\n');
            fprintf(fileID, '  mu: %f\n', mu);
            fprintf(fileID, '  Lipschitz Constant: %f\n', lipschitzConstant);
            fprintf(fileID, '----------------------------------------\n');
            fclose(fileID);
            
        catch ME
            % Handle exceptions and log to the failure file
            disp(['Failed to process file: ', filePath, ' due to ', ME.message]);
            fileID = fopen(failedLogFile, 'a');
            fprintf(fileID, 'Failed to process file: %s\n', filePath);
            fprintf(fileID, 'Error: %s\n', ME.message);
            fprintf(fileID, '----------------------------------------\n');
            fclose(fileID);
        end
    end
end

