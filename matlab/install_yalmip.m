urlwrite('https://github.com/yalmip/yalmip/archive/master.zip','yalmip.zip');
unzip('yalmip.zip','yalmip')
addpath(genpath([pwd filesep 'yalmip']));
savepath

%%%%%%%%%%%%INSTALL SOLVER FOR PROJECT:%%%%%%%%%%%%
% go to https://github.com/sqlp/sdpt3
% download the zip of the project
% extract the zip in the matlab folder
% open and run (in matlab) the file named install_sdpt3.m
% you can now test if the solver has been correctly installed
% by running the following line of code
yalmiptest('sdpt3')