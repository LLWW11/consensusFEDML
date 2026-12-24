function report=repair_summary(root,base,jobs)
%REPAIR_SUMMARY 严格按预算与快照合并已校验的补算记录，不覆盖独立核查的原始输入。
t=base;
for k=["2","All"]
    t.("WasExact"+k)=base.("Exact"+k);
    t.("RepairSec"+k)=zeros(height(t),1);
    t.("SolverSec"+k)=zeros(height(t),1);
    t.("OldRepairSec"+k)=zeros(height(t),1);
    t.("OfflineSec"+k)=zeros(height(t),1);
    t.("ProofSource"+k)=repmat("previous-analysis",height(t),1);
end
keys=strings(numel(jobs),1);errors=keys;done=false(size(keys));
for j=1:numel(jobs)
    task=jobs{j};i=task.id;arm=string(task.arm);
    keys(j)=string(task.key);
    t.("ProofSource"+arm)(i)="pending";
    file=fullfile(root,['OPT-' task.arm],[task.key '.mat']);
    assert(~base.("Exact"+arm)(i),'已认证的任务不允许覆盖。');
    if ~isfile(file), errors(j)="尚未返回"; continue; end
    a=load(file);
    assert(isequaln(a.job,task),'检查点不能与其他版本的数据混用。');
    t.("RepairSec"+arm)(i)=a.seconds;
    t.("SolverSec"+arm)(i)=a.solverSeconds;
    t.("OldRepairSec"+arm)(i)=a.oldSeconds;
    t.("OfflineSec"+arm)(i)=task.offlineSec;
    if isfield(a,'localSeconds'),t.("OfflineSec"+arm)(i)=t.("OfflineSec"+arm)(i)+a.localSeconds;end
    if ~a.done
        errors(j)=string(a.error);
        if errors(j)=="", errors(j)="判定进行中"; end
        continue
    end
    m=repair_validate(task,a);
    t.("ProofSource"+arm)(i)=string(a.source);
    t.("Lo"+arm)(i)=m.Objective;
    t.("Hi"+arm)(i)=m.Objective;
    t.("Exact"+arm)(i)=1;
    done(j)=true;
end
assert(all(t.Lo2<=t.HiAll),'两预算的目标值相互矛盾，不能发布汇总。');
assert(all(t.Lo2>=9*t.FixedP-t.FixedD & t.Lo2>=9*t.V2Served-t.V2Last & ...
    t.LoAll>=9*t.DynamicTwoServed-t.DynamicTwoLast),'与历史可行目标矛盾。');
for k=["2","All"]
    score=t.("Lo"+k);
    assert(all((score==t.("Hi"+k))==t.("Exact"+k)));
    score(~logical(t.("Exact"+k)))=NaN;
    t.("P"+k)=ceil(score/9);
    t.("D"+k)=9*t.("P"+k)-score;
    t.("Transport"+k)=100+16*t.("D"+k);
    t.("TotalSec"+k)=t.("WallSec"+k)+t.("OldRepairSec"+k)+t.("RepairSec"+k);
end
t.BudgetGain=t.PAll-t.P2;
t.V2Loss=t.P2-t.V2Served;
t.TwoLoss=t.PAll-t.DynamicTwoServed;
t.BudgetTimeSaving=t.Transport2-t.TransportAll;
t.BudgetTimeSaving(t.P2~=t.PAll)=NaN;
t=movevars(t,'Topology','Before','Topo');
t.Topo=[];
pending=table(keys(~done),errors(~done),'VariableNames',{'Task','Reason'});
milp_atomic(fullfile(root,'remaining.csv'),pending);
milp_atomic(fullfile(root,'paired.csv'),t);
% 各档必须先完整再发布均值。人数不同时不比较两种预算的传输时间差。
rows=cell(54,1);j=0;
for name=["Metro","OPEN","USNET","Germany50","TA2","ALL"]
    for u=[(1:8)/10,0]
        part=t((name=="ALL" | t.Topology==name) & (u==0 | t.U==u),:);
        q=struct('Topology',name,'U',u,'N',height(part),'Done2',sum(part.Exact2),...
            'DoneAll',sum(part.ExactAll),'Complete',all(part.Exact2 & part.ExactAll));
        for f=["FixedP","V2Served","DynamicTwoServed","P2","PAll","Transport2","TransportAll",...
                "BudgetGain","V2Loss","TwoLoss","WallSec2","WallSecAll","RepairSec2","RepairSecAll","TotalSec2","TotalSecAll"]
            q.(f)=mean(part.(f));
        end
        q.SameCountN=NaN;q.BudgetTimeSaving=NaN;
        if q.Complete
            q.SameCountN=nnz(part.P2==part.PAll);
            q.BudgetTimeSaving=mean(part.BudgetTimeSaving,'omitnan');
        end
        j=j+1;rows{j}=q;
    end
end
stats=struct2table(vertcat(rows{:}));
milp_atomic(fullfile(root,'summary.csv'),stats);
report=struct('Complete',all(done),'Pending',nnz(~done),'Summary',stats);
disp(stats(end,:));
end
