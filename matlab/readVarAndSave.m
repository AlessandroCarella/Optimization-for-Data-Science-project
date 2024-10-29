% Load the .mat file
data = load('C:\Users\alex1\Desktop\oppimizascion\matlab\problem.mat');

% Display the fields of the struct
fields = fieldnames(data.problem); % Assuming 'problem' is the name of the struct
for i = 1:length(fields)
    fprintf('%s: %s\n', fields{i}, mat2str(data.problem.(fields{i}))); % Print field name and value
end

% Open a text file for writing
%fileID = fopen('C:\Users\alex1\Desktop\oppimizascion\matlab\output.txt', 'w');