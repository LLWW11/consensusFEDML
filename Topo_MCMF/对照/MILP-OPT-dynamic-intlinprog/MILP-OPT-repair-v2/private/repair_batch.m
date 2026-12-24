function submitted=repair_batch(jobs,root,workers,legacy,limits,maxPasses,oldRoot)
%REPAIR_BATCH 多轮轮转调度。每次只让未完成的任务推进一个区间，资源不足则拆成两个可续算子问题。
if nargin<5,limits=[20 5000];end
if nargin<6,maxPasses=Inf;end
if nargin<7,oldRoot=fullfile(fileparts(fileparts(mfilename('fullpath'))),'previous');end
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

q=[];schedule=0;tasks={};
finished=0;passed=0;clock=tic;pass=0;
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
while any(todo) && pass<maxPasses
    pass=pass+1;ids=find(todo);tasks=jobs(ids);dest=paths(ids);
    count=numel(ids);finished=0;passed=0;
    fprintf('第 %d 遍，任务 %d，单次限 %.1f 秒及 %d 个分支节点。\n',pass,count,limits);
    status=zeros(count,1);
    parfor (i=1:count,schedule)
        item=tasks{i};
        st=repair_one(item,dest{i},legacy,oldRoot,limits);
        status(i)=double(st.done)-double(~isempty(st.error));
        if ~isempty(st.error),fprintf(2,'%s %s\n',item.key,st.error);end
        if ~isempty(q),send(q,{item.key,st.done,pass,count});end
    end
    % 有异常的任务保留现场，留待处理；已拆分的任务下次自动续算。
    todo(ids(status~=0))=false;
    fprintf('第 %d 遍已完成 %d，拆分待续 %d，异常 %d。\n',pass,nnz(status==1),nnz(status==0),nnz(status<0));
    if numel(ids)>0 && all(status<0),error('本遍任务均异常，请查看 repair_status。');end
end

    function progress(msg)
        %PROGRESS 区分本遍已返回任务和真正通过认证的任务。
        if msg{3}~=pass,return;end
        finished=finished+1;passed=passed+msg{2};
        if mod(finished,25)==0 || finished<=5 || msg{4}-finished<=5
            fprintf('本遍已返回 %d/%d，已认证 %d，最近 %s，累计 %.1f 秒\n',...
                finished,msg{4},passed,msg{1},toc(clock));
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
