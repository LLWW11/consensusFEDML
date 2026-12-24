function report=run_repair(workers,maxPasses)
%RUN_REPAIR 只补算独立复核尚未确定的预算与轮次。重复执行自动跳过已完成检查点。
if nargin<1, workers=40; end
if nargin<2, maxPasses=Inf; end
assert(isscalar(maxPasses) && maxPasses>=1 && floor(maxPasses)==maxPasses);
validateattributes(workers,{'numeric'},{'scalar','nonnegative','integer','finite'});
root=fullfile(fileparts(mfilename('fullpath')),'Results_repair');
[base,jobs]=repair_plan();
fprintf('OPT-2 待补 1942，OPT-All 待补 1223，共 3165。并行进程 %d。\n',workers);
started=tic;
repair_import(jobs,root);
repair_batch(jobs,root,workers,false,[20 5000],maxPasses);
report=repair_summary(root,base,jobs);
fprintf('本次入口用时 %.2f 秒，结果目录 %s\n',toc(started),root);
if ~report.Complete && isinf(maxPasses)
    error('Repair:Incomplete','仍有 %d 个任务需要检查，请查看 remaining.csv。',report.Pending);
end
end
