function report = test_U(topologies,epochs,outputDir,workers,reserved,batchSize)
%TEST_U 动态边缘精确实验。test_U 全跑，test_U('Metro',3,'Smoke',0) 串行小测。
%   默认每个拓扑每档 1000 轮一次 parfor，使用 40 个工作进程。
%   第四个参数指定进程数，0 表示串行自测。旧版第五、六参数只允许兼容的值。
project = fileparts(mfilename('fullpath'));
names = ["Metro","OPEN","USNET","Germany50","TA2"];
if nargin<1 || isempty(topologies), topologies=names; end
if nargin<2 || isempty(epochs), epochs=1000; end
if nargin<3 || isempty(outputDir), outputDir=fullfile(project,'Results'); end
if nargin<4 || isempty(workers), workers=40; end
if nargin<5, reserved=[]; end

validateattributes(epochs,{'double'},{'scalar','integer','>=',1,'<=',1000});
validateattributes(workers,{'double'},{'scalar','integer','nonnegative','finite'});
assert(nargin<6 || isempty(batchSize) || isequal(batchSize,epochs),...
    'MILP:Batch','每档只提交一次 parfor，请省略第六参数或令其等于每档轮数。');
[found,idx] = ismember(lower(reshape(string(topologies),1,[])),lower(names));
assert(all(found) && numel(unique(idx))==numel(idx),'拓扑名称无效或重复。');
names = names(idx);
start = tic;
assert(workers==0 || license('test','Distrib_Computing_Toolbox'),...
    'MILP:Parallel','并行实验需要 Parallel Computing Toolbox，未启动串行替代。');
params = check_milp(reserved);
% 保持临时路径对象到本次运行结束，随后恢复各进程自己的原路径。
clientEnv = milp_solver_path(); %#ok<NASGU>
if workers>0
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes',workers);
    end
    assert(~isa(pool,'parallel.ThreadPool'),'请使用进程池或指定 workers=0。');
    assert(pool.NumWorkers==workers,'MILP:PoolSize',...
        '进程池实际为 %d，要求 %d。请在新的 MATLAB 会话运行，原进程池未更改。',pool.NumWorkers,workers);
    % 建池后再检查每个进程，包括已经存在的池。失败时不写入任何轮次。
    workerEnv = parallel.pool.Constant(@milp_solver_path);
    paths = fetchOutputs(parfevalOnAll(pool,@probe_worker,1,workerEnv));
    assert(size(paths,1)==pool.NumWorkers,'MILP:Workers','工作进程自检返回数量异常。');
    fprintf('intlinprog workers OK: %d/%d\n',size(paths,1),pool.NumWorkers);
    for j=1:size(paths,1)
        if ~strcmp(paths{j,1},paths{j,2})
            fprintf('worker %d: [%s] -> [%s]\n',j,paths{j,1},paths{j,2});
        end
    end
end
root = fullfile(char(outputDir),sprintf('epoch%d',epochs));
if ~isfolder(root), mkdir(root); end
% 不同拓扑可分开提交。汇总文件以本次选择命名，以免相互覆盖。
config = struct('schema',5,'budget',milp_budget(),'params',params,'epochs',epochs,'workers',workers,...
    'matlab',version,'solver',params.solver,'batchSize',epochs,...
    'timing_scope','solver_call_wall_seconds');
fprintf('新增边缘预算 %g（仅计固定集合之外的非空组）\n',config.budget);
fprintf('每档 %d 轮，整档一次 parfor，工作进程 %d，计时 %s\n',epochs,workers,config.timing_scope);
fprintf('短试每次限 5 秒，最后复算初始限时 %g 秒。未认证轮次下次续跑自动加倍。\n',params.MaxTime);
for name=names
    run_topology(char(name),root,config);
end
report = milp_summary(root,names);
run = struct('topologies',names,'config',config,'elapsedSeconds',toc(start),...
    'finished',char(datetime('now')),'complete',all(report.Complete));
tag = char(join(names,'_'));
% 每次提交保留一份运行记录，防止续跑只留下最后一次耗时。
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
milp_atomic(fullfile(root,['run_' tag '_' stamp '.mat']),run);
fprintf('本次运行 %.2f 秒，结果目录 %s\n',run.elapsedSeconds,root);
if ~run.complete
    warning('MILP:Incomplete','有未认证快照，请检查 failures.csv。再次执行原命令可单独续跑失败轮次。');
end
end

function run_topology(name,root,config)
%RUN_TOPOLOGY 保存精确输入与运行配置，按利用率整档提交，恢复时仅计算未通过的轮次。
[s,cap] = milp_inputs(name);
folder = fullfile(root,name);
cp = fullfile(folder,'checkpoints');
if ~isfolder(cp), mkdir(cp); end
meta = fullfile(cp,'inputs.mat');
if isfile(meta)
    prev = load(meta);
    assert(isequaln(prev.s,s) && isequal(prev.cap,cap) && isequaln(prev.config,config),...
        'MILP:Resume','输入或运行配置改变，请使用新输出目录。');
else
    assert(isempty(dir(fullfile(cp,'u*.mat'))),'检查点缺少输入记录。');
    milp_atomic(meta,struct('s',s,'cap',cap,'config',config));
end
% 并行任务只传递建模参数和本档的容量，不向每个进程广播全部基线。
assert(isequal(config.budget,s.Budget),'工程配置在运行期间发生变化。');
small = rmfield(s,{'time_axis','topology_seed_matrix','TwoStage','A5','V2','DynamicTwo','FixedOpt','UpperAll','Sources'});
reference=milp_reference(s);
count = config.epochs;
params = config.params;
workers = config.workers;
% 每次分发一轮，减小调度粒度，减少慢轮对后续任务的影响。
schedule = 0;
if workers>0
    schedule = parforOptions(gcp('nocreate'),'RangePartitionMethod','fixed','SubrangeSize',1);
end
allRows = cell(count,8);
history = cell(1,8);
for u=1:8
    path = fullfile(cp,sprintf('u%02d.mat',u));
    state = struct('name',name,'u',u,'config',config,'rows',{cell(count,1)},...
        'seeds',s.topology_seed_matrix(1:count,u),'batches',zeros(0,4));
    if isfile(path)
        old = load(path);
        assert(isequaln(rmfield(old,{'rows','batches'}),rmfield(state,{'rows','batches'})) ...
            && isequal(size(old.rows),[count 1]),'检查点不匹配。');
        state = old;
    end
    pending = find(cellfun(@(r) isempty(r) || ~r.ok,state.rows));
    fprintf('%s U=%.1f 已认证 %d/%d\n',name,s.total_util(u),count-numel(pending),count);
    if ~isempty(pending)
        % 新档一次提交全部轮次。续跑时仅提交缺失或失败的轮次，异步接收结果并定期保存。
        ids = pending;
        fprintf('%s U=%.1f 提交 %d 轮\n',name,s.total_util(u),numel(ids));
        started = tic;
        batch = cap(:,:,ids,u);
        % 独立求解，不把基线作为初解或约束。
        lowerScore=reference(ids,u);
        rows = cell(numel(ids),1);
        previous = state.rows(ids);
        queue = [];
        if workers>0
            [queue,guard] = milp_progress(path,state,ids);
        end
        parfor (j=1:numel(ids),schedule)
            sample = batch(:,:,j);
            threshold = lowerScore(j);
            row = run_one(small,sample,params,threshold,previous{j});
            rows{j} = row;
            if ~isempty(queue), send(queue,{ids(j),row}); end
        end
        % 以 parfor 的完整返回值为准，关闭回调后再写入最终状态。
        if workers>0, delete(guard); end
        for j=1:numel(ids)
            row = rows{j};
            i = ids(j);
            if ~row.ok
                fprintf(2,'%s U=%.1f round=%d %s %s\n',name,s.total_util(u),i,row.status,row.message);
            end
            state.rows{i} = row;
        end
        elapsed = toc(started);
        passed = sum(cellfun(@(r) r.ok,state.rows(ids)));
        state.batches(end+1,:) = [numel(ids),passed,elapsed,workers];
        milp_atomic(path,state);
        fprintf('%s U=%.1f 本次通过 %d/%d，累计认证 %d/%d，%.2f 秒\n',name,s.total_util(u),...
            passed,numel(ids),count-numel(ids)+passed,count,elapsed);
        if passed==0 && all(cellfun(@(r) strcmp(r.status,'ERROR'),rows))
            error('MILP:Workers','整批接口失败，检查点已保存。首条错误 %s',rows{1}.message);
        end
    end
    history{u} = state.batches;
    allRows(:,u) = state.rows;
end
payload = struct('settings',s,'config',config,'rows',{allRows},'batches',{history});
% 与计时版 A5 相同，逐轮矩阵为「轮次 × 利用率」，汇总按第一维统计。
seconds = cellfun(@(r) r.seconds,allRows);
seconds(~cellfun(@(r) r.ok,allRows)) = NaN;
payload.solver_seconds_dynamic = seconds;
payload.timing_scope = config.timing_scope;
payload.pool_size = repmat(workers,1,8);
payload.solver_seconds_HFLSnF_fix = seconds;
payload.solver_mean_seconds_HFLSnF_fix = mean(seconds,1);
payload.solver_median_seconds_HFLSnF_fix = median(seconds,1);
p95 = prctile(seconds,95,1);
p95(any(isnan(seconds),1)) = NaN;
payload.solver_p95_seconds_HFLSnF_fix = p95;
milp_atomic(fullfile(folder,'snapshots.mat'),payload);
end

function row = run_one(s,cap,params,threshold,previous)
%RUN_ONE 未认证轮次续跑时扩大预算，累计此前求解时间，防止只统计成功的最后一次。
if ~isempty(previous)
    params.MaxTime = 2*previous.timeLimit;
end
row = milp_solve(s,cap,params,threshold);
if isempty(previous), return; end
row.runs = previous.runs+1;
row.runtime = row.runtime+previous.runtime;
row.verifySeconds = row.verifySeconds+previous.verifySeconds;
row.attempts = row.attempts+previous.attempts;
if isfinite(previous.seconds), row.seconds = row.seconds+previous.seconds; end
row.firstFailure = previous.firstFailure;
if isempty(row.firstFailure), row.firstFailure = previous.message; end
end

function paths = probe_worker(workerEnv)
%PROBE_WORKER 每个工作进程实际求解小型整数问题，验证路径、工具箱许可和整数约束。
env = workerEnv.Value;
actual = which('intlinprog');
try
    assert(strcmp(actual,env.solver),'预检后路径已变化。');
    opts = optimoptions('intlinprog','Display','off');
    % 连续松弛最优为 1.5，整数最优为 1。
    [x,~,flag] = intlinprog(-1,1,2,3,[],[],0,2,opts);
    assert(flag==1 && isscalar(x) && abs(x-1)<1e-6,'整数自检失败，退出标志 %d。',flag);
catch err
    error('MILP:WorkerProbe','工作进程原路径 [%s]，实际 [%s]。%s',env.before,actual,err.message);
end
paths = {env.before,actual};
end
