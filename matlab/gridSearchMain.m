function L = get_lipschitz_constant(folderPath, fileIndex, E, Q, mu, allFilesInInstancesFolder)
    % finding the lipschitz constant takes a long time so if the iteration is reiterated the vaiable is loaded from file instead of finding it again
    % Derive the filename for saving/loading the Lipschitz constant
    lipschitz_filename = fullfile(folderPath, [allFilesInInstancesFolder(fileIndex).name, '_lipschitz.mat']);
    % Check if the Lipschitz constant file exists and load it, otherwise calculate and save it
    if isfile(lipschitz_filename)
        fprintf('Loading Lipschitz constant from file: %s\n', lipschitz_filename);
        data = load(lipschitz_filename, '-mat');
        L = data.L;
    else
        fprintf('Calculating Lipschitz constant.\n');
        % Approximate the spectral norm of E using power iteration
        spectral_norm_E = norm(E);

        % Calculate the maximum eigenvalue of Q + mu*I
        max_eigenvalue_Q_mu = max(diag(Q)) + mu;
        
        % The Lipschitz constant L is the product of the spectral norm of E
        % and the maximum eigenvalue of Q + mu*I
        L = spectral_norm_E * max_eigenvalue_Q_mu;

        fprintf('Saving Lipschitz constant to file: %s\n', lipschitz_filename);
        save(lipschitz_filename, 'L', '-mat');
    end
end

function make_dirs_plot_folder()
    % Ensure the 'plots' directory exists
    plotsFolder = 'plots';
    if ~exist(plotsFolder, 'dir')
        mkdir(plotsFolder);
    end
end

function plotFilePath = plot_convergence_lagrangian(history, fileIndex, mu, epsilon, max_iter)
    plotsFolder = 'plots';
    plotFilename = sprintf('plot_fileIndex%d_mu%.1e_epsilon%.1e_maxIter%d.png', fileIndex, mu, epsilon, max_iter);
    plotFilePath = fullfile(plotsFolder, plotFilename);
    figure;
    plot(1:length(history), history);
    xlabel('Iteration');
    ylabel('Lagrangian Value');
    title('Convergence of the Lagrangian Dual Problem');
    saveas(gcf, plotFilePath);
    close(gcf); % Close the figure after saving
    fprintf('Saved the plot to file %s\n', plotFilename);
end

function results = update_results(results, fileIndex, mu, epsilon, max_iter, finalValue, plotFilePath)
    % Create a key for the results dictionary
    key = sprintf('fileIndex%d_mu%.1e_epsilon%.1e_maxIter%d', fileIndex, mu, epsilon, max_iter);
    % Store the final value and plot file path in the results dictionary
    results.(key) = struct('finalValue', finalValue, 'plotFilePath', plotFilePath);
end

function [bestResult, bestParams] = update_best_result(finalValue, bestResult, bestParams, fileIndex, mu, epsilon, max_iter)
    % Update the best result if the current one is better
    if finalValue < bestResult
        bestResult = finalValue;
        bestParams.fileIndex = fileIndex;
        bestParams.mu = mu;
        bestParams.epsilon = epsilon;
        bestParams.max_iter = max_iter;
    end
end

function save_results_to_json (results)
    % Save the results dictionary to a JSON file
    fid = fopen("results.json", 'w');
    if fid ~= -1
        fwrite(fid, jsonencode(results), 'char');
        fclose(fid);
        fprintf('Saved results to %s\n', "results.json");
    else
        fprintf('Error saving results to %s\n', "results.json");
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% MAIN %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
folderPath = '../instances generation (fortran)'; 
allFilesInInstancesFolder = dir(fullfile(folderPath, '*.dmx')); % Get all .dmx files paths

make_dirs_plot_folder();

% Define the parameter grid
fileIndexValues = 1:length(allFilesInInstancesFolder); % Assuming you want to test all files
muValues = [1e-3, 1e-2, 1e-1]; % Example values for mu
epsilonValues = [1e-6, 1e-5, 1e-4]; % Example values for epsilon
maxIterValues = [500, 1000, 2000]; % Example values for max_iter
alphas = [100, 1000];
ps = [0.3, 0.5];


% Initialize a variable to store the best result
bestResult = Inf;
bestParams = struct('fileIndex', [], 'mu', [], 'epsilon', [], 'max_iter', []);

% Initialize a struct to store all the results
results = struct();

% Grid search
for fileIndex = fileIndexValues
    for mu = muValues
        for epsilon = epsilonValues
            for max_iter = maxIterValues
                for alpha = alphas
                    for p = ps
                        fprintf('Testing with fileIndex=%d, mu=%.1e, epsilon=%.1e, max_iter=%d\n', ...
                                fileIndex, mu, epsilon, max_iter);

                        fprintf('Reading data from file: %s\n', fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name));
                        [Q, q, E, u, b] = get_problem_data(fullfile(folderPath, allFilesInInstancesFolder(fileIndex).name), alpha, p);

                        fprintf('Initializing lambda.\n');
                        lambda = zeros(size(b)); % Dual variable
                        
                        fprintf('Converting E and Q to sparse matrices\n');
                        E_sparse = sparse(E);
                        Q_sparse = sparse(Q);

                        L = get_lipschitz_constant(folderPath, fileIndex, E, Q, mu, allFilesInInstancesFolder);

                        % Step size
                        t = 1/L; % Step size, where L is the Lipschitz constant

                        fprintf('Starting fast gradient method.\n');
                        % Call the fast gradient method
                        [lambda_opt, history] = fast_gradient_method(E_sparse, q, u, b, Q_sparse, mu, max_iter, epsilon, t);

                        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                        %DECIDED NOT TO COMPILE THE PLOTS SINCE IT (PROBABLY) TAKES A LONG TIME AND, SINCE WE HAVE THE VALUES TO 
                        %RECREATE IT WE CAN JUST RUN THE PROGRAM ONCE MORE (ONLY WITH THE SPECIFIC PARAMETERS) AND SAVE THE PLOT  
                        
                        %fprintf('Plotting the convergence of the Lagrangian.\n');
                        % Save the convergence plot to a file
                        % plotFilePath = plot_convergence_lagrangian(history, fileIndex, mu, epsilon, max_iter);

                        plotFilePath = sprintf('plot_fileIndex%d_mu%.1e_epsilon%.1e_maxIter%d.png', fileIndex, mu, epsilon, max_iter)
                        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                        % Evaluate the result (e.g., using the final Lagrangian value)
                        finalValue = history(end);
                        
                        results = update_results(results, fileIndex, mu, epsilon, max_iter, finalValue, plotFilePath);
                        save_results_to_json (results)

                        % Update the best result if the current one is better
                        [bestResult, bestParams] = update_best_result(finalValue, bestResult, bestParams, fileIndex, mu, epsilon, max_iter);
                    end        
                end
            end    
        end
    end
end
