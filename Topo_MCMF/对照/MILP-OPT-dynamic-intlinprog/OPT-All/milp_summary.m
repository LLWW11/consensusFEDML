function report = milp_summary(root,names)
%MILP_SUMMARY 只读已生成的 snapshots.mat，按拓扑、利用率、两者组合和全体汇总。
%   例子：milp_summary('Results/epoch1000') 汇总分开提交的五拓扑。
if nargin<1, root=fullfile(fileparts(mfilename('fullpath')),'Results','epoch1000'); end
if nargin<2, names=["Metro","OPEN","USNET","Germany50","TA2"]; end
names = reshape(string(names),1,[]);
assert(~isempty(names) && numel(unique(names))==numel(names));
tables = cell(1,numel(names));
for i=1:numel(names)
    folder = fullfile(root,names(i));
    a = load(fullfile(folder,'snapshots.mat'));
    assert(a.config.schema==5 && a.config.budget==milp_budget() && a.config.batchSize==a.config.epochs && ...
        strcmp(a.timing_scope,'solver_call_wall_seconds') && all(a.pool_size==a.config.workers),...
        '请使用整档并行、完整单次调用计时版归档。');
    assert(strcmp(a.settings.TopoOption,names(i)) && isequal(size(a.rows),[a.config.epochs,8]));
    if i==1, config=a.config; end
    assert(isequaln(config,a.config),'不同进程数、求解环境或轮数的计时不能合并。');
    t = snapshot_table(a);
    milp_atomic(fullfile(folder,'snapshots.csv'),t);
    milp_atomic(fullfile(folder,'failures.csv'),t(~t.Certified,:));
    milp_atomic(fullfile(folder,'needs_audit.csv'),t(~t.AtBound | ~t.Certified,:));
    tables{i} = t;
end
t = vertcat(tables{:});
rows = cell(0,1);
for name=[names "ALL"]
    topo = name=="ALL" | t.Topology==name;
    for u=[1:8 0]
        part = t(topo & (u==0 | t.U==u/10),:);
        rows{end+1,1} = summarize_group(part,name,u,config); %#ok<AGROW>
    end
end
report = vertcat(rows{:});
tag = char(join(names,'_'));
milp_atomic(fullfile(root,['summary_' tag '.csv']),report);
disp(report(:,{'Topology','U','Certified','Complete','Served','Transport','WallMeanSec'}));
end

function t = snapshot_table(a)
%SNAPSHOT_TABLE 轮次作第一维，展开后每档连续排列。失败记录不填入模拟指标。
s = a.settings;
n = a.config.epochs;
r = vertcat(a.rows{:});
idx = (1:n)';
t = table(repmat(string(s.TopoOption),8*n,1),repelem(s.total_util(:),n),...
    repmat(idx,8,1),reshape(s.topology_seed_matrix(idx,:),[],1),...
    repmat(s.num_of_nodes-1,8*n,1),[r.ok]',string({r.status})',string({r.message})',...
    'VariableNames',{'Topology','U','Round','Seed','Clients','Certified','Status','Message'});
t.WallSec = [r.seconds]';
t.IntlinprogSec = [r.runtime]';
t.Algorithm = string({r.algorithm})';
t.ExitFlag = [r.exitflag]';
t.Attempts = [r.attempts]';
t.AtBound = [r.atBound]';
t.Runs = [r.runs]';
t.TimeLimit = [r.timeLimit]';
t.Budget = repmat(a.config.budget,height(t),1);
t.UpperAll = reshape(s.UpperAll(idx,:),[],1);
t.FixedP = reshape(s.FixedOpt.Served(idx,:),[],1);
t.FixedD = reshape(s.FixedOpt.Last(idx,:),[],1);
t.FirstFailure = string({r.firstFailure})';
t.RawAbsGap = [r.rawGap]';
t.VerifySec = [r.verifySeconds]';
t.ObjVal = [r.objval]';
t.ObjBound = [r.objbound]';
t.MIPGap = [r.mipgap]';
t.AbsGap = abs(t.ObjVal-t.ObjBound);
valid = t.Certified;
for key=["Served","Last","Groups","Largest","Transport","Aggregation","Total","Objective","NewCount"]
    values = nan(height(t),1);
    if any(valid)
        m = vertcat(r(valid).metrics);
        values(valid) = [m.(key)]';
    end
    t.(key) = values;
end
t.Edges = strings(height(t),1);
t.Added = t.Edges;
t.Ready = t.Edges;
t.Counts = t.Edges;
for j=find(valid)'
    for field=["Edges","Added","Ready","Counts"]
        values=r(j).metrics.(field);
        if ~isempty(values), t.(field)(j)=strjoin(string(values)," "); end
    end
end
t.GainVsFixed=t.Served-t.FixedP;
assert(all(t.Objective(valid)>=9*t.FixedP(valid)-t.FixedD(valid)));
for prefix=["TwoStage","A5","V2","DynamicTwo"]
    b = s.(prefix);
    for field=["Served","Last","Transport","Groups","Aggregation","Seconds"]
        t.(prefix+field) = reshape(b.(field)(idx,:),[],1);
    end
    t.(prefix+"CountLoss") = t.Served-t.(prefix+"Served");
    eligible = true(height(t),1);
    if isfield(b,'NewCount')
        t.(prefix+"NewCount")=reshape(b.NewCount(idx,:),[],1);
        eligible=t.(prefix+"NewCount")<=a.config.budget;
    end
    t.(prefix+"Eligible")=eligible;
    t.(prefix+"CountLoss")(~eligible)=NaN;
    same = valid & eligible & t.(prefix+"CountLoss")==0;
    gap = t.(prefix+"Transport")-t.Transport;
    gap(~same) = NaN;
    t.(prefix+"SameCountDelay") = gap;
    t.(prefix+"JointOptimal") = same & gap==0;
    assert(all(t.(prefix+"CountLoss")(valid & eligible)>=0) && all(gap(same)>=0),'可行基线超过精确解。');
end
end

function out = summarize_group(t,name,u,config)
%SUMMARIZE_GROUP 全部认证后才给出该组均值。同人数时间差只在人数最优子集统计。
epochs = config.epochs;
total = height(t);
good = nnz(t.Certified);
complete = total>0 && good==total;
if u==0, util=NaN; else, util=u/10; end
out = table(name,util,epochs,total,good,total-good,complete,complete && all(t.AtBound) && epochs==1000 && config.workers==40,...
    'VariableNames',{'Topology','U','Epochs','Expected','Certified','Failed','Complete','Formal'});
% 缺一轮时直接屏蔽整组，避免零人数、异常退出和未完成被混用。
for key=["Served","Last","Transport","Groups","Largest","Aggregation","Total","VerifySec","NewCount","GainVsFixed","FixedP","UpperAll"]
    out.(key) = mean(t.(key));
end
out.FullRate = mean(t.Served==t.Clients);
out.ZeroRate = mean(t.Served==0);
out.MaxAbsGap = max(t.AbsGap);
out.Retried = nnz(t.Attempts>1);
for key=["Wall","Intlinprog"]
    sec = t.(key+"Sec");
    out.(key+"MeanSec") = mean(sec);
    out.(key+"MedianSec") = median(sec);
    out.(key+"P95Sec") = prctile(sec,95);
    out.(key+"P99Sec") = prctile(sec,99);
end
for prefix=["TwoStage","A5","V2","DynamicTwo"]
    for field=["Served","Transport","CountLoss","Seconds"]
        out.(prefix+field) = mean(t.(prefix+field));
    end
    eligible=t.(prefix+"Eligible");
    out.(prefix+"CountLoss")=mean(t.(prefix+"CountLoss")(eligible));
    out.(prefix+"EligibleN")=nnz(eligible);
    tie = t.(prefix+"CountLoss")==0;
    out.(prefix+"CountOptimalRate") = mean(tie(eligible));
    out.(prefix+"JointOptimalRate") = mean(t.(prefix+"JointOptimal")(eligible));
    out.(prefix+"SameCountN") = nnz(tie);
    out.(prefix+"SameCountDelay") = mean(t.(prefix+"SameCountDelay")(tie));
end
if ~complete, out{1,9:end}=nan(1,width(out)-8); end
out.Budget=config.budget;
out.BoundProved=nnz(t.AtBound & t.Certified);
out.NeedsAudit=total-out.BoundProved;
out.AttemptMeanSec=mean(t.WallSec);
out.Workers = config.workers;
out.BatchSize = config.batchSize;
out.TimingScope = string(config.timing_scope);
end
