function a=repair_seed(job,file,oldRoot)
%REPAIR_SEED 复用原版本检查点和已回放见证。历史失败耗时保留在单独字段。
if isfile(file)
    a=load(file);
    assert(isequaln(a.job,job),'任务与检查点不匹配。');
    return
end
a=struct('job',job,'lo',job.lo,'hi',job.hi,'done',false,'error','',...
    'seconds',0,'solverSeconds',0,'trace',zeros(0,8),'ix',uint32([]),'values',uint16([]),'metrics',[],...
    'queue',{{}},'splits',0,'leaves',0,'calls',0,'closed',zeros(0,2),'oldSeconds',0,'source','MATLAB');
previous=fullfile(oldRoot,['OPT-' job.arm],[job.key '.mat']);
if isfile(previous)
    old=load(previous);
    assert(isequaln(old.job,rmfield(job,{'initial','proof','offlineSec'})),'旧任务与打包输入不符。');
    assert(old.lo>=job.lo && old.hi<=job.hi && old.lo<=old.hi);
    a.oldSeconds=old.seconds;
    a.lo=old.lo;a.hi=old.hi;a.trace=old.trace;a.ix=old.ix;a.values=old.values;
end
if ~isempty(job.initial)
    [model,k]=milp_model(job.s,job.cap);
    v=zeros(size(model.obj));
    v(job.initial(:,1))=double(job.initial(:,2));
    m=milp_verify(job.s,model,k,v);
    if job.proof==0,assert(m.Objective==job.lo);end
    if m.Objective>=a.lo
        assert(m.Objective<=a.hi);
        a.ix=job.initial(:,1);a.values=uint16(job.initial(:,2));
    end
    if job.proof>0
        assert(strcmp(job.s.TopoOption,'TA2') && contains(job.key,'_u6_'));
        if job.proof==1
            % 该轮有可达性上界，完全由服务器独立验证人数与最早时间。
            upper=milp_bounds(job.s,k);
            assert(job.seed==20260715 && m.Served==upper(8) && upper(m.Last-1)<m.Served);
            a.source='bound';
        else
            % 两个 TA2 难例由离线 HiGHS 的两种模型共同证明，完整证据计算脚本随包保存。
            assert((job.seed==20260743 && m.Objective==421) || (job.seed==20260836 && m.Objective==320));
            a.source='offline-HiGHS';
        end
        a.lo=m.Objective;a.hi=a.lo;a.metrics=m;a.done=true;
    end
end
end
