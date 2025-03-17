%%%%%%%%%%%%INSTALL SOLVER FOR PROJECT:%%%%%%%%%%%%
% go to https://it.mathworks.com/matlabcentral/fileexchange/52848-matlab-support-for-mingw-w64-c-c-fortran-compiler
% download and install the matlab C compiler extension
% run the following 2 commands
copyfile(fullfile(matlabroot,'extern','examples','mex','yprime.c'),'.','f')
mex -setup

% go to https://github.com/sqlp/sdpt3
% download the zip of the project
% extract the zip in the matlab folder
% open and run (in matlab) the file named install_sdpt3.m

% then run the following to check the installation
urlwrite('https://github.com/yalmip/yalmip/archive/master.zip','yalmip.zip');
unzip('yalmip.zip','yalmip')
addpath(genpath([pwd filesep 'yalmip']));
savepath

% you can now test if the solver has been correctly installed
% by running the following line of code
yalmiptest('sdpt3')
