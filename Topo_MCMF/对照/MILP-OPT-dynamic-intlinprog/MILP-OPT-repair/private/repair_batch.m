function submitted=repair_batch(jobs,root,workers,legacy)
%REPAIR_BATCH 两种预算的待补轮次混排，每个进程只写本轮独立文件，避免整档等待。
for name={'OPT-2','OPT-All'}
    folder=fullfile(root,name{1});
    if ~isfolder(folder), mkdir(folder); end
end
paths=cell(size(jobs));todo=true(size(jobs));
for j=1:numel(jobs)
    t=jobs{j};
    paths{j}=fullfile(root,['OPT-' t.arm],[t.key '.mat']);
    if isfile(paths{j})
        a=load(paths{j});
        assert(isequaln(t,a.job),'检查点与任务不符 %s',t.key);
        if a.done
            repair_validate(t,a);
            todo(j)=false;
        end
    end
end
submitted=nnz(todo);
fprintf('已完成 %d，实际提交 %d。\n',numel(jobs)-submitted,submitted);
if ~submitted, return; end
assert(license('test','Optimization_Toolbox'),'需要 MATLAB Optimization Toolbox。');
env=milp_solver_path(); %#ok<NASGU>
tasks=jobs(todo); dest=paths(todo);
q=[];schedule=0;
finished=0;passed=0;clock=tic;
if workers>0
    pool=gcp('nocreate');
    if isempty(pool), pool=parpool('Processes',workers); end
    assert(~isa(pool,'parallel.ThreadPool') && pool.NumWorkers==workers,...
        '并行池不匹配，请在新 MATLAB 会话中运行。');
    checks=fetchOutputs(parfevalOnAll(pool,@worker_check,1));
    assert(all(checks(:)) && numel(checks)==workers,'工作进程自检失败。');
    schedule=parforOptions(pool,'RangePartitionMethod','fixed','SubrangeSize',1);
    q=parallel.pool.DataQueue;
    afterEach(q,@progress);
end
ok=false(submitted,1);
parfor (i=1:submitted,schedule)
    item=tasks{i};
    state=repair_one(item,dest{i},legacy);
    ok(i)=state.done;
    if ~state.done, fprintf(2,'%s %s\n',item.key,state.error); end
    if ~isempty(q), send(q,[i,state.done]); end
end
fprintf('本次完成 %d/%d，未通过 %d。\n',nnz(ok),submitted,nnz(~ok));

    function progress(msg)
        %PROGRESS 只在主进程打印进度，实际恢复以独立检查点为准。
        finished=finished+1;passed=passed+msg(2);
        if mod(finished,25)==0 || finished<=3 || submitted-finished<=5 || ~msg(2)
            fprintf('已返回 %d/%d，通过 %d，最近 %s，累计 %.1f 秒\n',...
                finished,submitted,passed,tasks{msg(1)}.key,toc(clock));
        end
    end
end

function ok=worker_check()
%WORKER_CHECK 仅核对工具箱许可、原生路径与选项，无需求解任何已认证快照。
env=milp_solver_path();
opts=optimoptions('intlinprog','MaxTime',Inf,'MaxNodes',Inf,'AbsoluteGapTolerance',0,'RelativeGapTolerance',0);
ok=license('test','Optimization_Toolbox') && strcmp(which('intlinprog'),env.solver) && ...
    isinf(opts.MaxTime) && isinf(opts.MaxNodes);
end
