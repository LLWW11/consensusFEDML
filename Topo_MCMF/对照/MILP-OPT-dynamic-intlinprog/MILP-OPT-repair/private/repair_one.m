function state=repair_one(job,file,legacy)
%REPAIR_ONE 每完成一次判定即保存两端整数界和可行解。程序重启后只继续尚未证明的部分。
env=milp_solver_path(); %#ok<NASGU>
state=struct('job',job,'lo',job.lo,'hi',job.hi,'done',false,'error','',...
    'seconds',0,'solverSeconds',0,'trace',zeros(0,8),'ix',uint32([]),'values',uint16([]),'metrics',[]);
if isfile(file)
    state=load(file);
    assert(isequaln(state.job,job) && job.lo<=state.lo && state.lo<=state.hi && state.hi<=job.hi,...
        'Repair:Resume','任务输入或判定区间不匹配 %s',job.key);
    if state.done, return; end
    state.error='';
end
tick=tic;
try
    s=job.s;
    [model,k]=milp_model(s,job.cap);
    upper=milp_bounds(s,k);
    assert(upper(end)==job.upper && state.hi<=max(0,9*upper(end)-1),'放宽界与原始输入不一致。');
    % 每个正人数 p 的目标落在 [9p-8,9p-1]，可直接从整数区间还原人数上下界。
    while true
        lowP=ceil(state.lo/9);
        highP=ceil(state.hi/9);
        assert(lowP>0 && highP>=lowP);
        earliest=find(upper>=highP,1);
        state.hi=min(state.hi,9*highP-earliest);
        assert(state.lo<=state.hi,'已知可行分数与放宽上界冲突。');
        if state.lo==state.hi && ~isempty(state.ix), break; end
        if lowP<highP
            % 人数尚未定，先在八片完整网络上做单调二分。
            need=ceil((lowP+highP)/2); d=8;
        else
            % 人数已定只查时间。若分数已经唯一但没有见证，补一份原模型整数流。
            need=lowP; d=floor((9*need-state.hi+9*need-state.lo)/2);
        end
        before=[state.lo,state.hi];
        [v,m,flags,seconds]=repair_probe(s,model,k,need,d,legacy);
        state.solverSeconds=state.solverSeconds+seconds;
        if isempty(v)
            assert(all(flags==-2),'非明确不可行状态。');
            if lowP<highP
                state.hi=max(0,9*(need-1)-1);
            else
                state.hi=9*need-d-1;
            end
            if state.hi<state.lo
                % 两种求解结果与已知下界冲突，保留旧区间，不能错误宣布认证。
                state.hi=before(2);
                error('Repair:Conflict','两种判定与已知分数下界冲突。');
            end
        else
            assert(m.Objective>=state.lo && m.Objective<=state.hi,'见证与原有证明区间矛盾。');
            state.lo=m.Objective;
            [ix,~,values]=find(v);
            state.ix=uint32(ix); state.values=uint16(values);
        end
        state.trace(end+1,:)=[before need d flags state.lo state.hi];
        assert(state.lo==state.hi || diff(before)>state.hi-state.lo,'区间没有缩小。');
        state.seconds=state.seconds+toc(tick);
        milp_atomic(file,state);
        tick=tic;
    end
    % 对最终整数流再按未裁剪的八片模型做一次完整验证。
    v=zeros(size(model.obj)); v(state.ix)=double(state.values);
    m=milp_verify(s,model,k,v);
    assert(m.Objective==state.hi && state.lo==state.hi,'尚未获得同分可行解。');
    state.metrics=m; state.done=true;
catch err
    state.done=false; state.error=getReport(err,'basic','hyperlinks','off');
end
state.seconds=state.seconds+toc(tick);
milp_atomic(file,state);
end
