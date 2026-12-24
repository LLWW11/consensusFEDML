function check_repair_v2()
%CHECK_REPAIR_V2 在独立临时目录校验同步包，验证所有旧见证、二十六个认证结果和统计合并。
[base,jobs]=repair_plan();
root=tempname;
old=fullfile(fileparts(mfilename('fullpath')),'previous');
assert(repair_import(jobs,root)==26);
n=0;
for i=1:numel(jobs)
    j=jobs{i};
    if isempty(j.initial),continue;end
    a=repair_seed(j,fullfile(root,'unused.mat'),old);
    assert(~isempty(a.ix));
    n=n+1;
end
% 第 5 轮新解覆盖了已有的较低分见证，故见证条数保持不变。
assert(n==1657);
r=repair_summary(root,base,jobs);
assert(r.Pending==3139);
assert(repair_import(jobs,root)==26);
fprintf('INPUT OK %d / 26 / %d\n',n,r.Pending);
end
