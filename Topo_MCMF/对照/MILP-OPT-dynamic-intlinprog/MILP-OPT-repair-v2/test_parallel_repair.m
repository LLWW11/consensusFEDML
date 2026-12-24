function test_parallel_repair()
%TEST_PARALLEL_REPAIR 用两个进程试算 OPEN 的四条未决任务，确认重跑零提交及全量保留。
[base,jobs]=repair_plan();
use=cellfun(@(t) strcmp(t.s.TopoOption,'OPEN'),jobs);
root=tempname;
fprintf('TEST ROOT %s\n',root);
assert(nnz(use)==4);
n=repair_batch(jobs(use),root,2,false);
assert(n==4);
n=repair_batch(jobs(use),root,2,false);
assert(n==0);
r=repair_summary(root,base,jobs);
assert(~r.Complete && r.Pending==3161);
t=readtable(fullfile(root,'paired.csv'),'TextType','string');
assert(height(t)==40000 && all(t.Lo2(logical(base.Exact2))==base.Lo2(logical(base.Exact2))));
assert(all(t.LoAll(logical(base.ExactAll))==base.LoAll(logical(base.ExactAll))));
assert(all(t.Exact2(t.Topology=="OPEN")) && all(t.ExactAll(t.Topology=="OPEN")));
fprintf('PARALLEL RESUME OK\n');
end
