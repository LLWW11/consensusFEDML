function remaining=repair_status()
%REPAIR_STATUS 在另一 MATLAB 会话只读扫描补算进度，不启动并行池，不写检查点。
root=fullfile(fileparts(mfilename('fullpath')),'Results_repair');
[~,jobs]=repair_plan();
n=numel(jobs);
task=strings(n,1);arm=strings(n,1);state=repmat("未保存判定",n,1);
lo=zeros(n,1);hi=lo;seconds=lo;branches=lo;probes=lo;
for i=1:n
    t=jobs{i};arm(i)=string(t.arm);task(i)=string(t.key);
    lo(i)=t.lo;hi(i)=t.hi;
    file=fullfile(root,['OPT-' t.arm],[t.key '.mat']);
    if ~isfile(file), continue; end
    a=load(file);
    assert(isequaln(a.job,t),'检查点与输入不一致。');
    lo(i)=a.lo;hi(i)=a.hi;seconds(i)=a.seconds;
    branches(i)=numel(a.queue);probes(i)=a.calls;
    if a.done, state(i)="完成";
    elseif isempty(a.error), state(i)="已保存中间界";
    else, state(i)="错误"; end
end
for k=["2","All"]
    sel=arm==k;
    fprintf('OPT-%s 已完成 %d/%d，错误 %d\n',char(k),nnz(sel & state=="完成"),nnz(sel),nnz(sel & state=="错误"));
end
remaining=table(task,state,lo,hi,branches,probes,seconds);
remaining=remaining(state~="完成",:);
fprintf('还剩 %d 个任务。秒数为已保存的累计补算时间。\n',height(remaining));
disp(remaining(1:min(10,height(remaining)),:));
end
