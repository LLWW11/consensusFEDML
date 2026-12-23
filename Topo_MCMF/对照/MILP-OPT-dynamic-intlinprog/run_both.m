function reports=run_both(topologies,epochs,workers,outputRoot)
%RUN_BOTH 顺序运行两套独立工程，默认各 4 万轮，共用同一 40 进程池。
%   run_both([],1,2,tempname) 使用临时输出进行每档首轮小测。
if nargin<1,topologies=[];end
if nargin<2 || isempty(epochs),epochs=1000;end
if nargin<3 || isempty(workers),workers=40;end
if nargin<4,outputRoot='';end
root=fileparts(mfilename('fullpath'));
cwd=pwd;
back=onCleanup(@() cd(cwd));
if ~isempty(outputRoot)
    if ~isfolder(outputRoot),mkdir(outputRoot);end
    [ok,info]=fileattrib(outputRoot);assert(ok);
    outputRoot=info.Name;
end
names={'OPT-2','OPT-All'};
budgets=[2 Inf];
reports=cell(2,1);
for j=1:2
    folder=fullfile(root,names{j});
    cd(folder);
    assert(strcmpi(which('test_U'),fullfile(folder,'test_U.m')) && milp_budget()==budgets(j),...
        '入口或预算不匹配，请检查 MATLAB 路径。');
    output=fullfile(folder,'Results');
    if ~isempty(outputRoot),output=fullfile(outputRoot,names{j});end
    fprintf('===== %s, %s =====\n',names{j},output);
    reports{j}=test_U(topologies,epochs,output,workers);
    assert(all(reports{j}.Budget==budgets(j)));
end
fprintf('Both runs finished. Check failures.csv and needs_audit.csv in each project.\n');
end
