function m=repair_validate(job,a)
%REPAIR_VALIDATE 从原始上下界逐步回放每次收紧，并复核最终八时间片的整数解。
assert(isequaln(a.job,job) && a.done && isempty(a.error),'检查点未通过。');
[model,k]=milp_model(job.s,job.cap);
upper=milp_bounds(job.s,k);
assert(upper(end)==job.upper);
lo=job.lo;hi=job.hi;
if job.proof>0
    % 重验离线见证及其证明来源。旧服务器任务的记录仅用于追踪，不伪造返回状态。
    assert(~isempty(job.initial) && isequal(a.ix,job.initial(:,1)) && isequal(double(a.values),double(job.initial(:,2))));
    v=zeros(size(model.obj));v(a.ix)=double(a.values);m=milp_verify(job.s,model,k,v);
    assert(m.Objective==a.lo && a.lo==a.hi && a.lo>=lo && a.hi<=hi && isequaln(m,a.metrics));
    if job.proof==1
        assert(m.Served==upper(end) && upper(m.Last-1)<m.Served);
    else
        assert(job.proof==2 && strcmp(a.source,'offline-HiGHS') && strcmp(job.s.TopoOption,'TA2') && contains(job.key,'_u6_'));
        assert((job.seed==20260743 && a.lo==421) || (job.seed==20260836 && a.lo==320));
    end
    return
end
assert(isempty(a.queue));
for j=1:size(a.trace,1)
    line=a.trace(j,:);
    L=ceil(lo/9);H=ceil(hi/9);
    hi=min(hi,9*H-find(upper>=H,1));
    assert(isequal(line(1:2),[lo,hi]),'判定区间不连续。');
    p=line(3);d=line(4);
    if L<H
        assert(p==ceil((L+H)/2) && d==8);
    else
        assert(p==L && d==floor((18*L-hi-lo)/2));
    end
    if all(line(5:6)==-2)
        row=j-size(a.trace,1)+size(a.closed,1);
        if row>0,assert(a.closed(row,2)==a.closed(row,1)+1);end
        if L<H, hi=9*(p-1)-1; else, hi=9*p-d-1; end
    else
        assert(any(ismember(line(5:6),[1,2])) && line(7)>=max(lo,9*p-d) && line(7)<=hi);
        lo=line(7);
    end
    assert(isequal(line(7:8),[lo,hi]) && lo<=hi);
end
H=ceil(hi/9);hi=min(hi,9*H-find(upper>=H,1));
assert(a.lo==a.hi && lo==hi && a.lo==lo && a.seconds>=0 && a.solverSeconds>=0);
v=zeros(size(model.obj));
assert(numel(unique(a.ix))==numel(a.ix) && all(a.ix>=1 & a.ix<=numel(v)));
v(a.ix)=double(a.values);
m=milp_verify(job.s,model,k,v);
assert(m.Objective==hi && isequaln(m,a.metrics),'整数解或最优分数不符。');
end
