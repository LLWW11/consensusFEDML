function test_milp(workers)
%TEST_MILP 五拓扑各档首轮、零交付、基准案例、独立复核与续跑。默认串行。
if nargin<1, workers=0; end
path = tempname;
fprintf('Smoke output: %s\n',path);
report = test_U([],1,path,workers);
assert(all(report.Complete) && ~any(report.Formal) && height(report)==54);
root = fullfile(path,'epoch1');
assert(report.Expected(end)==40 && report.Certified(end)==40);
names = ["Metro","OPEN","USNET","Germany50","TA2"];
for name=names
    assert(verify_milp(fullfile(root,name))==8);
    a = load(fullfile(root,name,'snapshots.mat'));
    assert(all(cellfun(@(v) isequal(size(v),[1 4]) && v(1)==1 && v(4)==workers,a.batches)));
    check_timing(a,report,name);
end
params = check_milp;
[s,c] = milp_inputs('Metro');
zero = milp_solve(s,zeros(size(c(:,:,1,1))),params);
assert(zero.ok && zero.exitflag==1 && zero.metrics.Served==0 && zero.metrics.Transport==100);
% 不可能达到的基线应触发复算并拒绝，不得误判成已认证的零交付。
bad = milp_solve(s,zeros(size(c(:,:,1,1))),params,1);
assert(~bad.ok && bad.attempts==2 && strcmp(bad.status,'UNCERTIFIED'));
assert(all(report.IntlinprogMeanSec>=0 & report.IntlinprogMeanSec<=report.WallMeanSec));
% 全员同人数提前与重负载增员，分别复核两个目标。
for example=[4 7 37 2;8 1 22 5;8 7 19 5;8 5 7 6;8 8 22 6;8 19 27 7]'
    row = milp_solve(s,c(:,:,example(2),example(1)),params);
    assert(row.ok && row.metrics.Served==example(3) && row.metrics.Last==example(4));
end
% Germany50 的高负载回归样例，检查原始间隙和最大化界转换。
[g,b] = milp_inputs('Germany50');
row = milp_solve(g,b(:,:,1,8),params,149);
assert(row.ok && row.exitflag==1 && row.metrics.Objective==149 && abs(row.objbound-149)<1e-5);
again = test_U([],1,path,workers);
assert(isequaln(report,again),'续跑改变了已完成轮次或计时。');
check_retry(path,workers);
fprintf('MILP-OPT smoke OK\n');
end

function check_timing(a,report,name)
%CHECK_TIMING 对照单轮记录、A5 兼容计时字段及各利用率汇总，防止重复扣除复核时间。
t = report(report.Topology==name & ~isnan(report.U),:);
seconds = cellfun(@(r) r.seconds,a.rows);
assert(isequal(seconds,a.solver_seconds_HFLSnF_fix));
assert(isequal(t.WallMeanSec',a.solver_mean_seconds_HFLSnF_fix,mean(seconds,1)));
assert(isequal(t.WallMedianSec',a.solver_median_seconds_HFLSnF_fix,median(seconds,1)));
assert(isequal(t.WallP95Sec',a.solver_p95_seconds_HFLSnF_fix,prctile(seconds,95,1)));
end

function check_retry(path,workers)
%CHECK_RETRY 在临时归档模拟单轮未认证，确认只补这一轮、预算加倍且原耗时保留。
folder = fullfile(path,'epoch1','Metro');
cp = fullfile(folder,'checkpoints','u05.mat');
state = load(cp);
old = state.rows{1};
state.rows{1}.ok = false;
state.rows{1}.status = 'UNCERTIFIED';
state.rows{1}.message = 'test';
milp_atomic(cp,state);
report = test_U('Metro',1,path,workers);
a = load(fullfile(folder,'snapshots.mat'));
row = a.rows{1,5};
assert(all(report.Complete) && row.ok && row.runs==2 && row.timeLimit==2*old.timeLimit);
assert(row.seconds>=old.seconds && row.attempts>old.attempts && row.runtime>=old.runtime);
assert(isequal(cellfun(@(v) size(v,1),a.batches),[1 1 1 1 2 1 1 1]));
assert(verify_milp(folder)==8);
end
