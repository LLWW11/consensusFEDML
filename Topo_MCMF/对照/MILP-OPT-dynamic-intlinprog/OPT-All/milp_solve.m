function row = milp_solve(s,cap,params,minScore)
%MILP_SOLVE 使用 intlinprog 求解并认证一轮。异常时用另一算法或等价列顺序复算。
if nargin<4, minScore=0; end
row = struct('ok',false,'status','ERROR','message','','seconds',NaN,...
    'runtime',0,'verifySeconds',0,'objval',NaN,'objbound',NaN,'mipgap',NaN,...
    'exitflag',NaN,'algorithm','','attempts',0,'firstFailure','','rawGap',NaN,...
    'upper',[],'atBound',false,'runs',1,'timeLimit',params.MaxTime,...
    'metrics',[],'indices',[],'values',[]);
try
    % 工作进程若被重启或路径再次变化，在当前调用内重新选择本机原生函数。
    env = milp_solver_path(); %#ok<NASGU>
    % 和两套基线一样，容量已就绪才计时，完整求解函数返回后立即停止。
    timer = tic;
    row = solve_snapshot(s,cap,params,minScore,row);
    row.seconds = toc(timer);
    if row.ok
        row.metrics = milp_simulation_times(s,row.metrics);
    end
catch err
    row.ok = false;
    row.status = 'ERROR';
    row.message = sprintf('%s %s',err.identifier,err.message);
end
end

function row = solve_snapshot(s,cap,params,minScore,row)
%SOLVE_SNAPSHOT 完成建模、整数求解、解码和认证，必要的重试及其校验均计时。
try
    [model,k] = milp_model(s,cap);
    [upper,canReturn] = milp_bounds(s,k);
    row.upper = upper;
    full = strengthen(model,k,upper,canReturn);
    % 先直接尝试达到理论上界。失败仅表示需要求解完整问题，不能据此缩小可行域。
    d = find(upper==upper(end),1);
    probe = upper(end)>0;
    % 若可达全员，先在较小的固定子集试算。只有命中动态全局上界时才可接受。
    first = 1-double(probe)-double(probe && upper(end)==numel(k.x));
    % 所有流和开关变量都是整数，开关上下界为 0 和 1。
    intcon = 1:numel(model.obj);
    % 先短试两种完整模型，再给常规割与原列序较长时间，避免某一种设置拖住整档。
    for j=first:3
        algorithm = params.algorithms{max(1,min(j,2))};
        work = full;
        limit = params.MaxTime;
        if j<=0
            % 固定人数和截止前缀，消去截止后的弧。若可行，9P-D 已达全局上界。
            limit = min(5,limit);
            if j<0
                limit=min(limit,0.5);
                work.ub(k.z(k.isNew))=0;
            end
            work.lb(k.y(1:d)) = 1;
            work.ub(k.y(d+1:end)) = 0;
            late = k.to>d*s.num_of_nodes;
            work.ub([k.f(late);k.g(late);k.h(d+1:end)]) = 0;
            work.A(end+1,k.x) = 1;
            work.rhs(end+1,1) = upper(end);
            work.sense(end+1,1) = '=';
        elseif j==1
            % 给普通列序一次短尝试，余下难例改用带客户端可达约束的完整模型。
            limit = min(5,limit);
        elseif j==2
            limit = min(5,limit);
            work = add_client_cuts(full,k,s);
        elseif strcmp(algorithm,'reordered')
            algorithm = params.algorithms{1};
        end
        eq = work.sense=='=';
        order = intcon;
        options = optimoptions('intlinprog','Display','off','RelativeGapTolerance',...
            params.RelativeGapTolerance,'AbsoluteGapTolerance',params.AbsoluteGapTolerance,...
            'MaxTime',limit,'MaxNodes',params.MaxNodes);
        % 达界试算优先倒序，让截止片和启用变量排在大量弧变量之前。
        if j<=0 || strcmp(algorithm,'reordered')
            order = fliplr(order);
        end
        engine = algorithm;
        if strcmp(engine,'reordered'), engine = params.algorithms{1}; end
        if ~strcmp(engine,'default')
            options.Algorithm = engine;
        end
        % 旧版求解器复算时关闭自动割，改用客户端到端口可达性不等式。
        if j==2 && isprop(options,'CutGeneration') && ...
                (strcmp(engine,'legacy') || (strcmp(engine,'default') && ~isprop(options,'Algorithm')))
            options.CutGeneration = 'none';
        end
        % intlinprog 最小化 D-9P。提取最大化目标时翻转符号，绝对间隙保持不变。
        cost = -model.obj(order);
        A = work.A(~eq,order); b = work.rhs(~eq);
        Aeq = work.A(eq,order); beq = work.rhs(eq);
        lb = work.lb(order); ub = work.ub(order);
        row.attempts = row.attempts+1;
        row.algorithm = engine;
        row.exitflag = NaN;
        row.objval = NaN; row.objbound = NaN; row.mipgap = NaN; row.rawGap = NaN;
        timer = tic;
        try
            [x,fval,flag,info] = intlinprog(cost,intcon,A,b,Aeq,beq,lb,ub,options);
        catch err
            row.runtime = row.runtime+toc(timer);
            rethrow(err);
        end
        row.runtime = row.runtime+toc(timer);
        row.exitflag = flag;
        if isfield(info,'algorithm'), row.algorithm=char(info.algorithm); end
        if j<=0 || strcmp(algorithm,'reordered'), row.algorithm=[row.algorithm '-reverse']; end
        if isscalar(fval), row.objval=-fval; end
        if isfield(info,'absolutegap') && isscalar(info.absolutegap)
            row.rawGap = info.absolutegap;
            row.objbound = row.objval + row.rawGap;
            row.mipgap = row.rawGap/max(1,abs(row.objval));
        end
        if j<=0 && flag~=1 && flag~=-1, continue; end
        check = tic;
        try
            assert(flag==1,'MILP:Exit','intlinprog exitflag=%d, %s',flag,info.message);
            assert(isfinite(row.rawGap) && row.rawGap>=0 && row.rawGap<=1e-6,...
                'MILP:Gap','缺少有效的最优性界或绝对间隙未闭合。');
            r = struct('status','OPTIMAL','x',zeros(size(model.obj)),'runtime',row.runtime,...
                'objval',row.objval,'objbound',row.objbound,'mipgap',row.mipgap);
            r.x(order) = x;
            metrics = milp_verify(s,model,k,r);
            assert(metrics.Served<=upper(end) && (metrics.Served==0 || metrics.Served<=upper(metrics.Last)),...
                'MILP:Bound','结果违反放宽上界。');
            if j<=0
                assert(metrics.Served==upper(end) && metrics.Last==d,'未达到放宽上界。');
            end
            % 基线只用于事后核对，未将其作为优化模型约束。
            assert(metrics.Objective>=minScore,'MILP:Baseline','精确解低于已知可行调度。');
        catch err
            row.verifySeconds = row.verifySeconds+toc(check);
            row.status = 'UNCERTIFIED';
            row.message = sprintf('%s %s',err.identifier,err.message);
            if j==1, row.firstFailure = row.message; end
            % 短试的求解器界与已知方案冲突时，再试另一种设置。
            if flag==-1, break; end
            continue
        end
        row.verifySeconds = row.verifySeconds+toc(check);
        [ids,~,values] = find(round(r.x));
        row.indices = uint32(ids);
        row.values = uint16(values);
        row.atBound = metrics.Served==upper(end) && (metrics.Served==0 || metrics.Last==d);
        row.metrics = metrics;
        row.status = 'OPTIMAL';
        row.message = '';
        row.ok = true;
        break
    end
catch err
    row.status = 'ERROR';
    row.message = sprintf('%s %s',err.identifier,err.message);
end
end

function full = strengthen(model,k,upper,canReturn)
%STRENGTHEN 添加不会排除原问题最优值的可达性限制及截止片人数不等式。
full = model;
dead = ~canReturn(k.ready);
full.ub([k.z(dead);k.b(dead)]) = 0;
% 无法到云的代表流只能形成无用环流，可以全部删除。
full.ub(k.g(~canReturn(k.to))) = 0;
% 若 y 是长度 D 的前缀，则右侧按差分求和恰为 upper(D)，D=0 时为零。
cut = sparse(1,numel(model.obj));
cut(k.x) = 1;
cut(k.y) = -diff([0;upper]);
full.A = [full.A;cut];
full.rhs(end+1,1) = 0;
full.sense(end+1,1) = '<';
end

function work = add_client_cuts(work,k,s)
%ADD_CLIENT_CUTS 选中的客户端至少要能沿接入弧到达一个已启用的边缘端口。
% 对所有端口并行向前驱传播，允许同片多跳、经云中转及跨片等待。
N = s.num_of_nodes*s.num_layers;
adj = sparse(k.from,k.to,1,N,N);
reach = sparse(k.ready,1:numel(k.ready),1,N,numel(k.ready));
while true
    next = spones(reach+adj*reach);
    if isequal(next,reach), break; end
    reach = next;
end
M = numel(k.x);
cuts = sparse(M,numel(work.obj));
cuts(:,k.x) = speye(M);
cuts(:,k.z) = -reach(k.clients,:);
work.A = [work.A;cuts];
work.rhs = [work.rhs;zeros(M,1)];
work.sense = [work.sense;repmat('<',M,1)];
end
