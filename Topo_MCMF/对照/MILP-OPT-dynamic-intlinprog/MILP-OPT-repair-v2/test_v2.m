function test_v2()
%TEST_V2 回放所有离线见证，用旧版引擎验证限时拆分和跨进程恢复。
[base,jobs]=repair_plan();
root=tempname;mkdir(root);
prev=fullfile(fileparts(mfilename('fullpath')),'previous');
fprintf('TEMP=%s\n',root);
proven=cellfun(@(t)t.proof>0,jobs);
names=cellfun(@(t) string(t.key),jobs);
for i=find(proven)'
    job=jobs{i};
    a=repair_one(job,fullfile(root,[job.key '.mat']),true,prev,[3 500]);
    m=repair_validate(job,a);
    fprintf('%s %d %d %s\n',job.key,m.Served,m.Last,a.source);
end
assert(nnz(proven)==5);
idx=find(names=="OPT-All_TA2_u6_r0005");
job=jobs{idx};
[model,k]=milp_model(job.s,job.cap);
[w,~]=repair_cut(job.s,model,k,63,8);
a=repair_seed(job,fullfile(root,[job.key '.mat']),prev);
v=zeros(size(w.obj));v(a.ix)=double(a.values);v(k.y)=1;
eq=w.sense=='=';
assert(all(w.A(eq,:)*v==w.rhs(eq)) && all(w.A(~eq,:)*v<=w.rhs(~eq)) && all(v>=w.lb & v<=w.ub));
% 用原始未知任务验证并行，故意给每次判定很小的资源额度以触发拆分。
sel=proven | contains(names,'_OPEN_') | names=="OPT-2_TA2_u3_r0220";
n=repair_batch(jobs(sel),root,2,true,[.5 25],1);
assert(n==nnz(sel));
for i=find(sel)'
    j=jobs{i};
    a=load(fullfile(root,['OPT-' j.arm],[j.key '.mat']));
    assert(isempty(a.error),a.error);
    fprintf('PASS1 %s %g %g pending=%d\n',j.key,a.lo,a.hi,numel(a.queue));
end
r=repair_summary(root,base,jobs);
assert(r.Pending>=3165-n && r.Pending<=3160);
n2=repair_batch(jobs(sel),root,2,true,[2 500],1);
assert(n2==n-(3165-r.Pending));
r=repair_summary(root,base,jobs);
fprintf('V2 OK remaining=%d\n',r.Pending);
end
